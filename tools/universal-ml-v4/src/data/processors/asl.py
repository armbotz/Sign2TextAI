"""
ASLProcessor — Converts raw MediaPipe nested parquets into training-ready Arrow files.

Uses native PyArrow struct/list operations to extract landmarks without Python dict overhead.
Benchmark: ~35ms/file → ~50 min for 83K files (vs 4.7h with iterrows approach).

Input: per-video parquet files with nested struct columns (pose, face, left_hand, right_hand)
Output: Arrow IPC files with columns: video_id, text, keypoints, shape, class_id, split
"""
import os
import json
import logging
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
from typing import Dict, Any, Optional, List
from concurrent.futures import ProcessPoolExecutor, as_completed
from src.data.processors.base import AbstractDataProcessor
from src.core.io import ensure_dir

logger = logging.getLogger(__name__)

# --- 86 Point Selection Constants ---
# These indices are relative to the full MediaPipe Holistic output.
# See docs/data/data_documentation.md Section 3 for full anatomical reference.

# Pose: 8 upper body landmarks (shoulders, elbows, wrists, hips)
# from MediaPipe Pose (33 total, indices 0-32)
POSE_SELECT = sorted([11, 12, 13, 14, 15, 16, 23, 24])

# Face: 36 ASL grammar landmarks (brows, eyes, lips, oval)
# from MediaPipe Face Mesh (468 total, indices 0-467)
FACE_SELECT = sorted([
    # Brows (10)
    336, 296, 334, 293, 300, 107, 66, 105, 63, 70,
    # Eyes (8)
    362, 263, 386, 374, 33, 133, 159, 145,
    # Lips (14)
    61, 291, 37, 0, 267, 40, 270, 17, 84, 314, 181, 405, 146, 375,
    # Oval (4)
    152, 10, 234, 454
])

# Output layout: [8 pose, 36 face, 21 left_hand, 21 right_hand] = 86 landmarks
# Each landmark has 3 coordinates (x, y, z)
NUM_POSE = len(POSE_SELECT)      # 8
NUM_FACE = len(FACE_SELECT)      # 36
NUM_HAND = 21
NUM_LANDMARKS = NUM_POSE + NUM_FACE + NUM_HAND * 2  # 86

assert NUM_LANDMARKS == 86, f"Expected 86 landmarks, got {NUM_LANDMARKS}"


def _extract_keypoints_native(parquet_path: str) -> np.ndarray:
    """
    Extract (T, 86, 3) keypoints from a per-video parquet using native PyArrow ops.

    Uses combine_chunks().flatten() to access struct fields as flat numpy arrays,
    avoiding Python dict materialization entirely for ~5x speedup over to_pylist().
    All groups use offset-based extraction to handle variable-length lists per frame.

    Returns: np.ndarray of shape (T, 86, 3), dtype float32
    """
    table = pq.read_table(parquet_path)
    nf = len(table)
    result = np.zeros((nf, NUM_LANDMARKS, 3), dtype=np.float32)

    # --- Pose (8 selected from 33) ---
    _extract_landmark_group(
        table.column("pose"), result, nf,
        select_indices=POSE_SELECT, max_landmarks=33,
        out_offset=0
    )

    # --- Face (36 selected from 468) ---
    _extract_landmark_group(
        table.column("face"), result, nf,
        select_indices=FACE_SELECT, max_landmarks=468,
        out_offset=NUM_POSE  # 8
    )

    # --- Left Hand (all 21) ---
    _extract_landmark_group(
        table.column("left_hand"), result, nf,
        select_indices=None, max_landmarks=NUM_HAND,
        out_offset=NUM_POSE + NUM_FACE  # 44
    )

    # --- Right Hand (all 21) ---
    _extract_landmark_group(
        table.column("right_hand"), result, nf,
        select_indices=None, max_landmarks=NUM_HAND,
        out_offset=NUM_POSE + NUM_FACE + NUM_HAND  # 65
    )

    return result


def _extract_landmark_group(
    col: pa.ChunkedArray,
    result: np.ndarray,
    nf: int,
    select_indices: list,
    max_landmarks: int,
    out_offset: int
):
    """
    Extract landmarks from a PyArrow list<struct{x,y,z}> column using offsets.
    Handles variable-length lists per frame (e.g. some frames have 0 face landmarks).
    
    Args:
        col: ChunkedArray of list<struct{x,y,z}>
        result: output array (T, 86, 3) to write into
        nf: number of frames
        select_indices: if not None, select only these indices from each frame's landmarks.
                        if None, take all landmarks (up to max_landmarks).
        max_landmarks: maximum number of landmarks expected per frame
        out_offset: starting column index in the output array
    """
    arr = col.combine_chunks()
    offsets = arr.offsets.to_numpy()
    flat = arr.flatten()

    if len(flat) == 0:
        return  # All frames are empty

    fx = flat.field("x").to_numpy(zero_copy_only=False).astype(np.float32)
    fy = flat.field("y").to_numpy(zero_copy_only=False).astype(np.float32)
    fz = flat.field("z").to_numpy(zero_copy_only=False).astype(np.float32)

    for i in range(nf):
        start, end = offsets[i], offsets[i + 1]
        n = end - start  # number of landmarks in this frame
        if n == 0:
            continue

        if select_indices is not None:
            # Select specific indices (e.g. 8 from 33 pose, 36 from 468 face)
            for k, idx in enumerate(select_indices):
                if idx < n:
                    pos = start + idx
                    result[i, out_offset + k, 0] = fx[pos]
                    result[i, out_offset + k, 1] = fy[pos]
                    result[i, out_offset + k, 2] = fz[pos]
        else:
            # Take all landmarks (hands: all 21)
            take = min(n, max_landmarks)
            result[i, out_offset:out_offset + take, 0] = fx[start:start + take]
            result[i, out_offset:out_offset + take, 1] = fy[start:start + take]
            result[i, out_offset:out_offset + take, 2] = fz[start:start + take]


def _process_single_file(args):
    """Worker function for multiprocessing. Returns (video_file, gloss, kp, shape) or None."""
    parquet_path, video_file, gloss = args
    try:
        kp = _extract_keypoints_native(parquet_path)
        return (video_file, gloss, kp.flatten().tolist(), list(kp.shape))
    except Exception as e:
        return None


class ASLProcessor(AbstractDataProcessor):
    """
    Converts raw MediaPipe nested Parquet files into
    the optimized 86-point Arrow format for training.

    Produces Arrow files with columns:
        - video_id: str
        - text: str (gloss label — named 'text' for ArrowSourceBlock compatibility)
        - keypoints: list<float> (flattened T*86*3)
        - shape: list<int> [T, 86, 3]
        - class_id: int (gloss → integer class mapping)
        - split: str
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.output_dir = self.config.get(
            "output_dir",
            "data/training_ready/asl_citizen_arrow"
        )
        self.raw_keypoints_dir = self.config.get(
            "raw_keypoints_dir",
            "data/keypoints/asl_citizen/all"
        )
        self.csv_splits_dir = self.config.get(
            "csv_splits_dir",
            "data/ASLCitizen/ASL_Citizen/splits"
        )
        self.force_reprocess = self.config.get("force_reprocess", False)
        self.num_workers = self.config.get("num_workers", 0)
        # e.g. ["train", "test"] → combine these CSVs into one training arrow file
        self.combine_splits_for_train = self.config.get("combine_splits_for_train", None)

    def process(self, raw_path: str = None, output_path: str = None):
        """
        Process all splits (train, val, test).
        Builds a unified vocabulary first, then processes each split.
        If combine_splits_for_train is set (e.g. ["train", "test"]),
        those CSVs are merged into one combined training arrow file.
        """
        ensure_dir(self.output_dir)
        splits = ["train", "val", "test"]

        # 1. Build unified vocabulary from ALL splits
        vocab_path = os.path.join(self.output_dir, "gloss_vocab.json")
        if os.path.exists(vocab_path) and not self.force_reprocess:
            with open(vocab_path, "r") as f:
                gloss_to_id = json.load(f)
            logger.info(f"Loaded vocab with {len(gloss_to_id)} glosses from {vocab_path}")
        else:
            gloss_to_id = self._build_vocabulary(splits)
            with open(vocab_path, "w") as f:
                json.dump(gloss_to_id, f, indent=2)
            logger.info(f"Built vocab: {len(gloss_to_id)} glosses → {vocab_path}")

        # 2. Determine which splits to combine vs process individually
        combine = self.combine_splits_for_train or []
        individual_splits = [s for s in splits if s not in combine]

        # 3. Process combined training split (if configured)
        if combine:
            combined_name = combine[0]  # Name the output after the first split
            out_path = os.path.join(self.output_dir, f"asl_citizen_{combined_name}.arrow")

            if os.path.exists(out_path) and not self.force_reprocess:
                logger.info(f"Combined split exists at {out_path}, skipping.")
            else:
                csv_paths = []
                for s in combine:
                    csv_path = os.path.join(self.csv_splits_dir, f"{s}.csv")
                    if os.path.exists(csv_path):
                        csv_paths.append(csv_path)
                    else:
                        logger.warning(f"CSV not found for combined split {s}: {csv_path}")

                if csv_paths:
                    # Concatenate CSVs
                    combined_df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
                    combined_csv = os.path.join(self.output_dir, f"_combined_{combined_name}.csv")
                    combined_df.to_csv(combined_csv, index=False)
                    logger.info(
                        f"Combined splits {combine} → {len(combined_df)} rows for '{combined_name}'"
                    )
                    self._process_split(combined_csv, out_path, combined_name, gloss_to_id)
                    os.remove(combined_csv)  # Clean up temp CSV

        # 4. Process remaining individual splits
        for split in individual_splits:
            csv_path = os.path.join(self.csv_splits_dir, f"{split}.csv")
            if not os.path.exists(csv_path):
                logger.warning(f"CSV not found for split {split}: {csv_path}")
                continue

            out_path = os.path.join(self.output_dir, f"asl_citizen_{split}.arrow")

            if os.path.exists(out_path) and not self.force_reprocess:
                logger.info(f"Split {split} exists at {out_path}, skipping.")
                continue

            self._process_split(csv_path, out_path, split, gloss_to_id)

    def _build_vocabulary(self, splits: List[str]) -> Dict[str, int]:
        """Build gloss→class_id mapping from all split CSVs."""
        all_glosses = set()
        for split in splits:
            csv_path = os.path.join(self.csv_splits_dir, f"{split}.csv")
            if not os.path.exists(csv_path):
                continue
            df = pd.read_csv(csv_path)
            glosses = df["Gloss"].dropna().unique()
            all_glosses.update(str(g).upper().strip() for g in glosses)

        sorted_glosses = sorted(all_glosses)
        gloss_to_id = {g: i for i, g in enumerate(sorted_glosses)}
        logger.info(f"Vocabulary: {len(gloss_to_id)} unique glosses")
        return gloss_to_id

    def _process_split(
        self,
        csv_path: str,
        output_path: str,
        split_name: str,
        gloss_to_id: Dict[str, int]
    ):
        """Process one split with chunked Arrow writing to keep memory bounded."""
        logger.info(f"Processing split: {split_name} from {csv_path}")
        df_csv = pd.read_csv(csv_path)

        # Build work items
        work_items = []
        for _, row in df_csv.iterrows():
            video_file = row["Video file"]
            gloss = str(row["Gloss"]).upper().strip()

            parquet_name = video_file.replace(".mp4", ".parquet")
            parquet_path = os.path.join(self.raw_keypoints_dir, parquet_name)

            if not os.path.exists(parquet_path):
                parquet_path = os.path.join(self.raw_keypoints_dir, video_file + ".parquet")
                if not os.path.exists(parquet_path):
                    continue

            work_items.append((parquet_path, video_file, gloss))

        logger.info(f"  {split_name}: {len(work_items)} matched files out of {len(df_csv)} CSV rows")

        if not work_items:
            logger.warning(f"No matched files for split {split_name}")
            return

        # Arrow schema for chunked writing
        schema = pa.schema([
            ("video_id", pa.utf8()),
            ("text", pa.utf8()),
            ("keypoints", pa.list_(pa.float32())),
            ("shape", pa.list_(pa.int32())),
            ("class_id", pa.int32()),
            ("split", pa.utf8()),
        ])

        CHUNK_SIZE = 2000  # Write every 2000 items to keep memory ~150MB
        total_written = 0
        errored = 0

        # Chunk accumulators
        video_ids = []
        texts = []
        keypoints_flat = []
        shapes = []
        class_ids = []
        splits_col = []

        def _flush_chunk(writer):
            """Write accumulated data as a RecordBatch and clear buffers."""
            nonlocal video_ids, texts, keypoints_flat, shapes, class_ids, splits_col, total_written
            if not video_ids:
                return
            batch = pa.record_batch({
                "video_id": video_ids,
                "text": texts,
                "keypoints": pa.array(keypoints_flat, type=pa.list_(pa.float32())),
                "shape": pa.array(shapes, type=pa.list_(pa.int32())),
                "class_id": pa.array(class_ids, type=pa.int32()),
                "split": splits_col,
            }, schema=schema)
            writer.write_batch(batch)
            total_written += len(video_ids)
            # Clear buffers to free memory
            video_ids = []
            texts = []
            keypoints_flat = []
            shapes = []
            class_ids = []
            splits_col = []

        def _accumulate(vf, gl, kp_list, sh_list):
            video_ids.append(vf)
            texts.append(gl)
            keypoints_flat.append(kp_list)
            shapes.append(sh_list)
            class_ids.append(gloss_to_id.get(gl, -1))
            splits_col.append(split_name)

        with pa.OSFile(output_path, "wb") as f:
            with pa.ipc.new_file(f, schema) as writer:

                # Process in chunks to cap memory usage
                for chunk_start in range(0, len(work_items), CHUNK_SIZE):
                    chunk = work_items[chunk_start:chunk_start + CHUNK_SIZE]

                    if self.num_workers > 1:
                        # Multiprocessing: submit ONLY this chunk
                        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                            results = list(executor.map(_process_single_file, chunk))
                        for result in results:
                            if result is None:
                                errored += 1
                                continue
                            vf, gl, kp, sh = result
                            video_ids.append(vf)
                            texts.append(gl)
                            keypoints_flat.append(kp)
                            shapes.append(sh)
                            class_ids.append(gloss_to_id.get(gl, -1))
                            splits_col.append(split_name)
                        del results  # Free worker results immediately
                    else:
                        # Sequential path
                        for parquet_path, video_file, gloss in chunk:
                            try:
                                kp = _extract_keypoints_native(parquet_path)
                                video_ids.append(video_file)
                                texts.append(gloss)
                                keypoints_flat.append(kp.flatten().tolist())
                                shapes.append(list(kp.shape))
                                class_ids.append(gloss_to_id.get(gloss, -1))
                                splits_col.append(split_name)
                            except Exception as e:
                                logger.error(f"Error processing {parquet_path}: {e}")
                                errored += 1

                    # Flush this chunk to disk and free memory
                    _flush_chunk(writer)
                    logger.info(
                        f"  [{split_name}] {total_written}/{len(work_items)} written to disk"
                    )

        logger.info(
            f"Wrote {total_written} items to {output_path} "
            f"({errored} errors, {len(df_csv) - len(work_items)} skipped)"
        )
