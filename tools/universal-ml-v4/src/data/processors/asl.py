import pandas as pd
import pyarrow as pa
import os
import logging
import torch
import numpy as np
from typing import Dict, Any, Optional, List
from src.data.processors.base import AbstractDataProcessor
from src.core.io import ensure_dir

logger = logging.getLogger(__name__)

# --- 86 Point Selection Constants ---
POSE_INDICES = [11, 12, 13, 14, 15, 16, 23, 24]
FACE_MP_INDICES = [
    # Brows
    336, 296, 334, 293, 300, 107, 66, 105, 63, 70,
    # Eyes
    362, 263, 386, 374, 33, 133, 159, 145,
    # Lips
    61, 291, 37, 0, 267, 40, 270, 17, 84, 314, 181, 405, 146, 375,
    # Oval
    152, 10, 234, 454
]
# Face landmarks start at flattened index 33
FACE_INDICES = [idx + 33 for idx in FACE_MP_INDICES]
# Left hand: 501-521 (21 points)
LHAND_INDICES = list(range(501, 522))
# Right hand: 522-542 (21 points)
RHAND_INDICES = list(range(522, 543))

SELECTED_86_INDICES = POSE_INDICES + FACE_INDICES + LHAND_INDICES + RHAND_INDICES

class ASLProcessor(AbstractDataProcessor):
    """
    Converts raw MediaPipe nested Parquet files into 
    the optimized 86-point Arrow format.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.output_dir = self.config.get("output_dir", "data/training_ready/asl_citizen_arrow")
        self.raw_keypoints_dir = self.config.get("raw_keypoints_dir", "data/keypoints/asl_citizen/all")
        self.csv_splits_dir = self.config.get("csv_splits_dir", "data/ASLCitizen/ASL_Citizen/splits")

    def process(self, raw_path: str = None, output_path: str = None):
        """
        Process train, val, and test splits.
        """
        ensure_dir(self.output_dir)
        splits = ["train", "val", "test"]
        
        for split in splits:
            csv_path = os.path.join(self.csv_splits_dir, f"{split}.csv")
            out_path = os.path.join(self.output_dir, f"asl_citizen_{split}.arrow")
            
            if os.path.exists(out_path) and not self.config.get("force_reprocess", False):
                logger.info(f"Split {split} already exists at {out_path}, skipping.")
                continue
                
            self._process_split(csv_path, out_path, split)

    def _process_split(self, csv_path: str, output_path: str, split_name: str):
        logger.info(f"Processing split: {split_name} from {csv_path}")
        df_csv = pd.read_csv(csv_path)
        
        # Column names from data doc: "Video file", "Gloss"
        items = []
        for _, row in df_csv.iterrows():
            video_file = row["Video file"]
            gloss = row["Gloss"]
            
            # Match parquet file
            parquet_path = os.path.join(self.raw_keypoints_dir, video_file.replace(".mp4", ".parquet"))
            if not os.path.exists(parquet_path):
                # Try direct name if .mp4 isn't there
                parquet_path = os.path.join(self.raw_keypoints_dir, video_file + ".parquet")
                if not os.path.exists(parquet_path):
                    logger.warning(f"Parquet not found for {video_file}")
                    continue
            
            try:
                processed_kp = self._extract_keypoints(parquet_path)
                
                items.append({
                    "video_id": video_file,
                    "gloss": gloss,
                    "keypoints": processed_kp.flatten().tolist(),
                    "shape": list(processed_kp.shape),
                    "split": split_name
                })
            except Exception as e:
                logger.error(f"Error processing {parquet_path}: {e}")
                continue

        if not items:
            logger.warning(f"No items processed for split {split_name}")
            return

        # Write to Arrow
        table = pa.Table.from_pylist(items)
        with pa.OSFile(output_path, 'wb') as f:
            with pa.ipc.new_file(f, table.schema) as writer:
                writer.write_table(table)
        logger.info(f"Successfully wrote {len(items)} items to {output_path}")

    def _extract_keypoints(self, parquet_path: str) -> np.ndarray:
        """
        Reads nested parquet and returns (T, 86, 3) array.
        """
        df = pd.read_parquet(parquet_path)
        num_frames = len(df)
        
        # We'll build a (T, 543, 3) array first
        full_kp = np.zeros((num_frames, 543, 3), dtype=np.float32)
        
        for i, row in df.iterrows():
            # 1. Pose (33)
            pose = row["pose"]
            if pose is not None and len(pose) > 0:
                for j, p in enumerate(pose):
                    if j < 33:
                        full_kp[i, j] = [p['x'], p['y'], p['z']]
            
            # 2. Face (468)
            face = row["face"]
            if face is not None and len(face) > 0:
                for j, p in enumerate(face):
                    if j < 468:
                        full_kp[i, j + 33] = [p['x'], p['y'], p['z']]
            
            # 3. Left Hand (21)
            lh = row["left_hand"]
            if lh is not None and len(lh) > 0:
                for j, p in enumerate(lh):
                    if j < 21:
                        full_kp[i, j + 501] = [p['x'], p['y'], p['z']]
            # Note: if lh is [] or None, it stays zeros (Correct as per doc)

            # 4. Right Hand (21)
            rh = row["right_hand"]
            if rh is not None and len(rh) > 0:
                for j, p in enumerate(rh):
                    if j < 21:
                        full_kp[i, j + 522] = [p['x'], p['y'], p['z']]
                        
        # Select the 86 points
        selected_kp = full_kp[:, SELECTED_86_INDICES, :]
        return selected_kp
