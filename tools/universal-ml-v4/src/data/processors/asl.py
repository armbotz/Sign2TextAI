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
# Raw extraction: 3 coordinates (x, y, z) + confidence
# Final output: 7 channels (x, y, z, vx, vy, vz, confidence)
NUM_POSE = len(POSE_SELECT)      # 8
NUM_FACE = len(FACE_SELECT)      # 36
NUM_HAND = 21
NUM_LANDMARKS = NUM_POSE + NUM_FACE + NUM_HAND * 2  # 86
NUM_CHANNELS = 7  # x, y, z, vx, vy, vz, confidence

assert NUM_LANDMARKS == 86, f"Expected 86 landmarks, got {NUM_LANDMARKS}"


def _extract_keypoints_native(data_source) -> np.ndarray:
    """
    Extract (T, 86, 7) feature tensor from a per-video parquet.

    Channels: [x, y, z, vx, vy, vz, confidence]
    - vx/vy/vz: frame-to-frame velocity (vectorized np.diff)
    - confidence: pose visibility for body landmarks, 1.0 for face/hands

    Returns: np.ndarray of shape (T, 86, 7), dtype float32
    """
    if isinstance(data_source, str):
        table = pq.read_table(data_source)
    else:
        table = data_source
        
    nf = len(table)
    coords = np.zeros((nf, NUM_LANDMARKS, 3), dtype=np.float32)
    confidence = np.ones((nf, NUM_LANDMARKS), dtype=np.float32)

    # --- Pose (8 selected from 33) — has visibility ---
    _extract_landmark_group(
        table.column("pose"), coords, nf,
        select_indices=POSE_SELECT, max_landmarks=33,
        out_offset=0, confidence_out=confidence,
        has_visibility=True
    )

    # --- Face (36 selected from 468) — no visibility, confidence=1.0 when present ---
    _extract_landmark_group(
        table.column("face"), coords, nf,
        select_indices=FACE_SELECT, max_landmarks=468,
        out_offset=NUM_POSE,  # 8
        confidence_out=confidence, has_visibility=False
    )

    # --- Left Hand (all 21) — no visibility, confidence=1.0 when present ---
    _extract_landmark_group(
        table.column("left_hand"), coords, nf,
        select_indices=None, max_landmarks=NUM_HAND,
        out_offset=NUM_POSE + NUM_FACE,  # 44
        confidence_out=confidence, has_visibility=False
    )

    # --- Right Hand (all 21) — no visibility, confidence=1.0 when present ---
    _extract_landmark_group(
        table.column("right_hand"), coords, nf,
        select_indices=None, max_landmarks=NUM_HAND,
        out_offset=NUM_POSE + NUM_FACE + NUM_HAND,  # 65
        confidence_out=confidence, has_visibility=False
    )

    features = _compute_motion_features(coords, confidence)
    return _trim_resting_frames(features)


def _trim_resting_frames(kp: np.ndarray, initial_threshold: float = 0.001, window: int = 5, pad: int = 5) -> np.ndarray:
    """
    Trims start and end frames where both wrists have very low velocity / are resting.
    Inputs:
        kp: (T, 86, 7) array where channels 3,4,5 are vx, vy, vz
    Outputs:
        (T_cropped, 86, 7) array
    """
    T = kp.shape[0]
    if T <= window * 2 + pad * 2:
        return kp  # Too short to safely trim
        
    # Wrist indices in 86-node layout: 4 (Left), 5 (Right)
    # Velocity channels: 3 (vx), 4 (vy), 5 (vz)
    
    # 1. Get raw velocity magnitude for both wrists: sqrt(vx^2 + vy^2 + vz^2)
    v_mag = np.linalg.norm(kp[:, [4, 5], 3:6], axis=-1)  # (T, 2)
    
    # 2. Maximum motion of either wrist in this frame
    wrist_motion = v_mag.max(axis=1)  # (T,)
    
    # 3. Smooth the motion using moving average to avoid dropping micro-pauses
    kernel = np.ones(window) / window
    smoothed_motion = np.convolve(wrist_motion, kernel, mode='same')
    
    # 4. Find active frames based on motion and confidence
    active_mask = smoothed_motion > initial_threshold
    
    # Only consider frames active if at least one wrist is visible
    conf = kp[:, [4, 5], 6].max(axis=1)  # (T,)
    active_mask = active_mask & (conf > 0.1)
    
    active_indices = np.where(active_mask)[0]
    
    if len(active_indices) == 0:
        return kp  # No active frames found, return original
        
    # 5. Determine start and end, adding context padding
    first_idx = max(0, active_indices[0] - pad)
    last_idx = min(T, active_indices[-1] + pad + 1)
    
    return kp[first_idx:last_idx]


def _compute_motion_features(coords: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """
    Compute 7-channel features from raw coordinates + confidence.

    Input:
        coords:     (T, 86, 3) — raw x, y, z
        confidence:  (T, 86)    — visibility for pose, 1.0 for face/hands

    Output:
        (T, 86, 7) — [x, y, z, vx, vy, vz, confidence]
    """
    T = coords.shape[0]

    # Velocity: vectorized frame difference, padded with 0 at t=0
    vel = np.zeros_like(coords)  # (T, 86, 3)
    if T > 1:
        vel[1:] = coords[1:] - coords[:-1]  # (T-1, 86, 3)

    # Stack all channels: [x, y, z, vx, vy, vz, confidence]
    conf = confidence[..., np.newaxis]  # (T, 86, 1)
    return np.concatenate([coords, vel, conf], axis=-1).astype(np.float32)  # (T, 86, 7)


def _extract_landmark_group(
    col: pa.ChunkedArray,
    result: np.ndarray,
    nf: int,
    select_indices: list,
    max_landmarks: int,
    out_offset: int,
    confidence_out: np.ndarray = None,
    has_visibility: bool = False,
):
    """
    Extract landmarks from a PyArrow list<struct{x,y,z[,visibility]}> column.
    Handles variable-length lists per frame.

    Args:
        col: ChunkedArray of list<struct{x,y,z}> or list<struct{x,y,z,visibility}>
        result: output array (T, 86, 3) to write into
        nf: number of frames
        select_indices: if not None, select only these indices from each frame's landmarks.
        max_landmarks: maximum number of landmarks expected per frame
        out_offset: starting column index in the output array
        confidence_out: (T, 86) array to write confidence into
        has_visibility: if True, extract the 'visibility' struct field
    """
    arr = col.combine_chunks()
    offsets = arr.offsets.to_numpy()
    flat = arr.flatten()

    if len(flat) == 0:
        # Mark confidence as 0 for missing landmarks
        if confidence_out is not None:
            n_out = len(select_indices) if select_indices else max_landmarks
            confidence_out[:, out_offset:out_offset + n_out] = 0.0
        return

    fx = flat.field("x").to_numpy(zero_copy_only=False).astype(np.float32)
    fy = flat.field("y").to_numpy(zero_copy_only=False).astype(np.float32)
    fz = flat.field("z").to_numpy(zero_copy_only=False).astype(np.float32)
    fv = None
    if has_visibility:
        fv = flat.field("visibility").to_numpy(zero_copy_only=False).astype(np.float32)

    for i in range(nf):
        start, end = offsets[i], offsets[i + 1]
        n = end - start  # number of landmarks in this frame
        if n == 0:
            # No landmarks detected this frame — confidence=0
            if confidence_out is not None:
                n_out = len(select_indices) if select_indices else max_landmarks
                confidence_out[i, out_offset:out_offset + n_out] = 0.0
            continue

        if select_indices is not None:
            # Select specific indices (e.g. 8 from 33 pose, 36 from 468 face)
            for k, idx in enumerate(select_indices):
                if idx < n:
                    pos = start + idx
                    result[i, out_offset + k, 0] = fx[pos]
                    result[i, out_offset + k, 1] = fy[pos]
                    result[i, out_offset + k, 2] = fz[pos]
                    if fv is not None and confidence_out is not None:
                        confidence_out[i, out_offset + k] = fv[pos]
                else:
                    if confidence_out is not None:
                        confidence_out[i, out_offset + k] = 0.0
        else:
            # Take all landmarks (hands: all 21)
            take = min(n, max_landmarks)
            result[i, out_offset:out_offset + take, 0] = fx[start:start + take]
            result[i, out_offset:out_offset + take, 1] = fy[start:start + take]
            result[i, out_offset:out_offset + take, 2] = fz[start:start + take]
            if fv is not None and confidence_out is not None:
                confidence_out[i, out_offset:out_offset + take] = fv[start:start + take]
            # Mark un-detected landmarks as confidence=0
            if confidence_out is not None and take < max_landmarks:
                confidence_out[i, out_offset + take:out_offset + max_landmarks] = 0.0


def _process_single_file(work_item):
    """
    Worker function for multiprocessing. 
    Processes a single grouped video file and all its associated sentence slices.
    Returns list of tuples: (sentence_name, gloss, sentence, kp_bytes, shape, class_ids)
    """
    parquet_path, video_file, sentences_meta = work_item
    try:
        import pyarrow.parquet as pq
        import pyarrow.compute as pc
        
        # Load the massive parquet once
        table = pq.read_table(parquet_path)
        
        results = []
        for meta in sentences_meta:
            start_t = meta["start"]
            end_t = meta["end"]
            
            # Slice if timestamps are valid numbers
            if start_t is not None and end_t is not None and not np.isnan(start_t) and not np.isnan(end_t):
                # Small epsilon for floating point fuzziness
                expr = (pc.field('timestamp') >= start_t - 0.001) & (pc.field('timestamp') <= end_t + 0.001)
                sub_table = table.filter(expr)
            else:
                sub_table = table
                
            if sub_table.num_rows == 0:
                continue

            kp = _extract_keypoints_native(sub_table)  # (T, 86, 7)
            results.append((meta["sentence_name"], meta["gloss"], meta["sentence"], kp.tobytes(), list(kp.shape), meta["class_ids"]))
        return results
    except Exception as e:
        logger.debug(f"Error processing {parquet_path}: {e}")
        return None


class ASLProcessor(AbstractDataProcessor):
    """
    Converts raw MediaPipe nested Parquet files into
    the optimized 86-point Arrow format for training.

    Produces Arrow files with columns:
        - video_id: str
        - text: str (gloss label — named 'text' for ArrowSourceBlock compatibility)
        - keypoints: list<float> (flattened T*86*7)
        - shape: list<int> [T, 86, 7]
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
        raw_splits = self.config.get("csv_splits", ["train", "val", "test"])
        if isinstance(raw_splits, list):
            self.csv_splits = {s: s for s in raw_splits}
        else:
            self.csv_splits = raw_splits
            
        self.dataset_prefix = self.config.get("dataset_prefix", "asl_citizen")
        
        self.force_reprocess = self.config.get("force_reprocess", False)
        self.num_workers = self.config.get("num_workers", 0)
        self.vocab_path = self.config.get("vocab_path", None)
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
        
        # 1. Build unified vocabulary from ALL splits
        if self.vocab_path and os.path.exists(self.vocab_path):
            with open(self.vocab_path, "r") as f:
                gloss_to_id = json.load(f)
            logger.info(f"Loaded externally provided vocab: {len(gloss_to_id)} glosses from {self.vocab_path}")
        else:
            vocab_path = self.vocab_path or os.path.join(self.output_dir, "gloss_vocab.json")
            if os.path.exists(vocab_path) and not self.force_reprocess:
                with open(vocab_path, "r") as f:
                    gloss_to_id = json.load(f)
                logger.info(f"Loaded vocab with {len(gloss_to_id)} glosses from {vocab_path}")
            else:
                gloss_to_id = self._build_vocabulary(self.csv_splits)
                with open(vocab_path, "w") as f:
                    json.dump(gloss_to_id, f, indent=2)
                logger.info(f"Built vocab: {len(gloss_to_id)} glosses → {vocab_path}")

        # 2. Determine which splits to combine vs process individually
        combine = self.combine_splits_for_train or []
        individual_splits = {k: v for k, v in self.csv_splits.items() if k not in combine}

        # 3. Process combined training split (if configured)
        if combine:
            combined_name = combine[0]  # Name the output after the first split
            out_path = os.path.join(self.output_dir, f"{self.dataset_prefix}_{combined_name}.arrow")

            if os.path.exists(out_path) and not self.force_reprocess:
                logger.info(f"Combined split exists at {out_path}, skipping.")
            else:
                csv_paths = []
                for s in combine:
                    if s not in self.csv_splits: continue
                    split_path = self.csv_splits[s]
                    csv_path = os.path.join(self.csv_splits_dir, f"{split_path}.csv")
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
        for split_key, split_path in individual_splits.items():
            csv_path = os.path.join(self.csv_splits_dir, f"{split_path}.csv")
            if not os.path.exists(csv_path):
                logger.warning(f"CSV not found for split {split_key}: {csv_path}")
                continue

            out_path = os.path.join(self.output_dir, f"{self.dataset_prefix}_{split_key}.arrow")

            if os.path.exists(out_path) and not self.force_reprocess:
                logger.info(f"Split {split_key} exists at {out_path}, skipping.")
                continue

            self._process_split(csv_path, out_path, split_key, gloss_to_id)

    def _build_vocabulary(self, splits: dict) -> Dict[str, int]:
        """Build gloss→class_id mapping from all split CSVs."""
        all_glosses = set()
        for split_path in splits.values():
            csv_path = os.path.join(self.csv_splits_dir, f"{split_path}.csv")
            if not os.path.exists(csv_path):
                continue
            df = pd.read_csv(csv_path)
            col_gloss = "GLOSS" if "GLOSS" in df.columns else "Gloss"
            if col_gloss not in df.columns:
                continue
                
            glosses = df[col_gloss].dropna().unique()
            # Tokenize by space for Sequence-based inputs
            for seq in glosses:
                for word in str(seq).split():
                    all_glosses.add(word.upper().strip())

        sorted_glosses = sorted(list(all_glosses))
        gloss_to_id = {g: i for i, g in enumerate(sorted_glosses)}
        # Add special tokens natively
        if "<unk>" not in gloss_to_id:
            gloss_to_id["<unk>"] = len(gloss_to_id)
        if "<blank>" not in gloss_to_id:
            gloss_to_id["<blank>"] = len(gloss_to_id)
            
        logger.info(f"Vocabulary: {len(gloss_to_id)} unique glosses (including specials)")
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
        
        col_video = "VIDEO_NAME" if "VIDEO_NAME" in df_csv.columns else "Video file"
        col_sentence_id = "SENTENCE_NAME" if "SENTENCE_NAME" in df_csv.columns else col_video
            
        col_gloss = "GLOSS" if "GLOSS" in df_csv.columns else "Gloss"
        col_sentence = "SENTENCE" if "SENTENCE" in df_csv.columns else None

        # Determine sequence behavior based on dataset schema
        is_sequence = "SENTENCE" in df_csv.columns

        # Build work items grouped by video file to minimize Disk I/O
        work_items = []
        df_grouped = df_csv.groupby(col_video)
        
        for video_file, group in df_grouped:
            if video_file is None or pd.isna(video_file): continue
            video_file_str = str(video_file)

            parquet_name = video_file_str.replace(".mp4", ".parquet")
            if not parquet_name.endswith(".parquet"):
                parquet_name += ".parquet"
                
            parquet_path = os.path.join(self.raw_keypoints_dir, parquet_name)

            if not os.path.exists(parquet_path):
                # Try raw video nested
                parquet_path_train = os.path.join(self.raw_keypoints_dir, "train", parquet_name)
                parquet_path_val = os.path.join(self.raw_keypoints_dir, "val", parquet_name)
                if os.path.exists(parquet_path_train):
                    parquet_path = parquet_path_train
                elif os.path.exists(parquet_path_val):
                    parquet_path = parquet_path_val
                else:
                    continue

            sentences_meta = []
            for _, row in group.iterrows():
                gloss_text = str(row.get(col_gloss, "")).strip().upper()
                sentence_text = str(row.get(col_sentence, "")) if col_sentence else ""
                s_name = str(row.get(col_sentence_id, video_file_str))
                
                start_t = float(row["START_REALIGNED"]) if "START_REALIGNED" in row else None
                end_t = float(row["END_REALIGNED"]) if "END_REALIGNED" in row else None
                
                if is_sequence:
                    words = gloss_text.split()
                    unk = gloss_to_id.get("<unk>", -1)
                    class_ids = [gloss_to_id.get(w, unk) for w in words]
                else:
                    class_ids = gloss_to_id.get(gloss_text, -1)
                
                sentences_meta.append({
                    "gloss": gloss_text,
                    "sentence": sentence_text,
                    "start": start_t,
                    "end": end_t,
                    "sentence_name": s_name,
                    "class_ids": class_ids
                })
                
            if sentences_meta:
                work_items.append((parquet_path, video_file_str, sentences_meta))

        # Flattened row estimation for logs
        total_rows_to_process = sum(len(wi[2]) for wi in work_items)
        logger.info(f"  {split_name}: {total_rows_to_process} slices queued from {len(work_items)} matched unique videos.")

        if not work_items:
            logger.warning(f"No matched files for split {split_name}")
            return

        # Arrow schema for chunked writing
        class_id_type = pa.list_(pa.int32()) if is_sequence else pa.int32()
        schema = pa.schema([
            ("video_id", pa.utf8()),
            ("text", pa.utf8()),
            ("sentence", pa.utf8()),
            ("keypoints", pa.large_binary()),
            ("shape", pa.list_(pa.int32())),
            ("class_id", class_id_type),
            ("split", pa.utf8()),
        ])

        CHUNK_SIZE = 500  # Lowered from 2000 to prevent PyArrow Memory Spikes (loads ~100 original video files concurrently instead of 2000)
        total_written = 0
        errored = 0

        # Chunk accumulators
        video_ids = []
        texts = []
        sentences_col = []
        keypoints_flat = []
        shapes = []
        class_ids = []
        splits_col = []

        def _flush_chunk(writer):
            """Write accumulated data as a RecordBatch and clear buffers."""
            nonlocal video_ids, texts, sentences_col, keypoints_flat, shapes, class_ids, splits_col, total_written
            if not video_ids:
                return
            batch = pa.record_batch({
                "video_id": video_ids,
                "text": texts,
                "sentence": sentences_col,
                "keypoints": pa.array(keypoints_flat, type=pa.large_binary()),
                "shape": pa.array(shapes, type=pa.list_(pa.int32())),
                "class_id": pa.array(class_ids, type=class_id_type),
                "split": splits_col,
            }, schema=schema)
            writer.write_batch(batch)
            total_written += len(video_ids)
            # Clear buffers to free memory
            video_ids = []
            texts = []
            sentences_col = []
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

                # Persistent pool — workers stay alive across all chunks
                pool = ProcessPoolExecutor(max_workers=self.num_workers) if self.num_workers > 1 else None

                try:
                    for chunk_start in range(0, len(work_items), CHUNK_SIZE):
                        chunk = work_items[chunk_start:chunk_start + CHUNK_SIZE]

                        if pool is not None:
                            results_lists = list(pool.map(_process_single_file, chunk))
                            for res_list in results_lists:
                                if res_list is None:
                                    errored += 1
                                    continue
                                for result in res_list:
                                    s_name, gl, sent, kp, sh, ids = result
                                    video_ids.append(s_name)
                                    texts.append(gl)
                                    sentences_col.append(sent)
                                    keypoints_flat.append(kp)
                                    shapes.append(sh)
                                    class_ids.append(ids)
                                    splits_col.append(split_name)
                            del results_lists
                        else:
                            # Sequential path
                            for wi in chunk:
                                res_list = _process_single_file(wi)
                                if res_list is None:
                                    errored += 1
                                    continue
                                for result in res_list:
                                    s_name, gl, sent, kp, sh, ids = result
                                    video_ids.append(s_name)
                                    texts.append(gl)
                                    sentences_col.append(sent)
                                    keypoints_flat.append(kp)
                                    shapes.append(sh)
                                    class_ids.append(ids)
                                    splits_col.append(split_name)

                        # Flush this chunk to disk and free memory
                        _flush_chunk(writer)
                        logger.info(
                            f"  [{split_name}] {total_written}/{len(work_items)} written to disk"
                        )
                finally:
                    if pool is not None:
                        pool.shutdown(wait=False)

        logger.info(
            f"Wrote {total_written} items to {output_path} "
            f"({errored} errors, {len(df_csv) - len(work_items)} skipped)"
        )
