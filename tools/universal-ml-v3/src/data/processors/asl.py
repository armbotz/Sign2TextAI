
import os
import glob
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path
from typing import List, Optional
from rich.progress import track
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

from src.data.processors.base import AbstractProcessor
from src.data.constants import SELECTED_INDICES
from src.core.config import ProcessorConfig

# Attempt to import mediapipe, handle failure gracefully if just planning code structure?
# User wants implementation. Assuming 'mediapipe' is installed or will be.
try:
    import mediapipe as mp
except ImportError:
    mp = None

class ASLCitizenProcessor(AbstractProcessor):
    def __init__(self, config: ProcessorConfig):
        super().__init__(Path(config.keypoints_export_path).parent) # Processed path is parent of keypoints
        self.config = config
        self.raw_path = Path(config.raw_path)
        self.keypoints_path = Path(config.keypoints_export_path)
        self.keypoints_path.mkdir(parents=True, exist_ok=True)
        
        # Indices
        self.selected_indices = SELECTED_INDICES
        self.num_kp = len(self.selected_indices)

    def extract_keypoints(self) -> None:
        """
        Stage 1: Raw Video -> Parquet
        Iterates through all CSVs (train/test/val) to find unique videos and process them.
        """
        if mp is None:
            raise ImportError("MediaPipe is not installed. Cannot run extraction.")

        # 1. Gather all unique video files from CSVs
        # Expecting 'splits' folder in raw_path
        splits_dir = self.raw_path / "splits"
        dfs = []
        for split in ["train", "test", "val"]:
            csv_path = splits_dir / f"{split}.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                df['split'] = split
                dfs.append(df)
            else:
                print(f"Warning: Split file {csv_path} not found.")
        
        full_df = pd.concat(dfs, ignore_index=True)
        # 'Video file' column contains filenames
        # Check uniqueness
        unique_videos = full_df['Video file'].unique()
        
        print(f"Found {len(unique_videos)} unique videos to process.")
        
        # 2. Process Loop
        # We can parallelize this (ProcessPool). For simplicity, let's keep it sequential or simple loop first, 
        # or use a helper for parallel execution.
        
        # We'll define a static helper function outside class for picklability if we used multiprocessing, 
        # but for now, simple loop to demonstrate logic.
        
        videos_dir = self.raw_path / "videos"
        
        for video_file in track(unique_videos, description="Extracting Keypoints..."):
            stem = Path(video_file).stem
            output_file = self.keypoints_path / f"{stem}.parquet"
            
            if output_file.exists() and not self.config.rerun_extraction:
                continue
                
            # Run Extraction
            video_path = videos_dir / video_file
            if not video_path.exists():
                # print(f"Missing video: {video_file}")
                continue
                
            self._process_single_video(video_path, output_file)

    def _process_single_video(self, video_path: Path, output_path: Path):
        """
        Runs MediaPipe Holistics on a single video and saves result.
        """
        import cv2 # Local import to avoid global dependency if not extracting
        
        cap = cv2.VideoCapture(str(video_path))
        frames_data = []
        
        with mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True
        ) as holistic:
            while cap.isOpened():
                success, image = cap.read()
                if not success:
                    break
                
                # Recolor
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = holistic.process(image_rgb)
                
                # Extract
                # We need to flatten: Pose(33) + Face(468) + LH(21) + RH(21) = 543
                # Then select the 86 indices.
                
                # Helper to get array from NormalizedLandmarkList
                def get_landmarks(landmarks, count):
                    if landmarks:
                        return [[lm.x, lm.y, lm.z] for lm in landmarks.landmark]
                    else:
                        return [[0.0, 0.0, 0.0] for _ in range(count)]

                pose = get_landmarks(results.pose_landmarks, 33)
                face = get_landmarks(results.face_landmarks, 468)
                lh = get_landmarks(results.left_hand_landmarks, 21)
                rh = get_landmarks(results.right_hand_landmarks, 21)
                
                # Concatenate all (0-542)
                full_frame = pose + face + lh + rh # List concatenation
                
                # Convert to numpy for indexing
                full_np = np.array(full_frame, dtype=np.float32) # (543, 3)
                
                # Select indices
                selected = full_np[self.selected_indices] # (86, 3)
                
                frames_data.append(selected.flatten()) # (258,)

        cap.release()
        
        if not frames_data:
            return 
            
        # Save to Parquet
        # DataFrame: Time x Features
        # Columns: f0...f257
        cols = [f"f{i}" for i in range(len(frames_data[0]))]
        df_out = pd.DataFrame(frames_data, columns=cols)
        
        # Use PyArrow to save
        table = pa.Table.from_pandas(df_out)
        pq.write_table(table, output_path)

    def process(self, output_filename: str = "asl_citizen.arrow") -> Path:
        """
        Stage 2: Conversion
        Loads Parquets matching the configured splits and merges them into one Arrow file.
        """
        output_path = self.output_dir / output_filename
        
        if output_path.exists() and not self.config.rerun_conversion:
             print(f"Dataset {output_path} already exists. Skipping conversion.")
             return output_path

        # 1. Identify valid splits
        splits_dir = self.raw_path / "splits"
        target_splits = self.config.merge_splits
        
        print(f"Merging splits: {target_splits}")
        
        # 2. Collect files
        final_video_ids = []
        final_features = []
        
        # We need to read the CSVs again to know which files belong to which split
        # And ensure we preserve labels later (metadata) - though raw -> arrow usually just features + ID.
        # Labels come from the loader matching ID -> Label.
        
        for split in target_splits:
             csv_path = splits_dir / f"{split}.csv"
             if not csv_path.exists():
                 continue
             
             df = pd.read_csv(csv_path)
             # Filter for videos that actually have parquets processed
             
             for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Loading {split}"):
                 video_file = row['Video file']
                 stem = Path(video_file).stem
                 pq_path = self.keypoints_path / f"{stem}.parquet"
                 
                 if not pq_path.exists():
                     # If stage 1 failed or video missing, we skip
                     continue
                 
                 # Read Parquet
                 table = pq.read_table(pq_path)
                 # Converting to numpy (Time, Feats)
                 data = table.to_pandas().to_numpy(dtype=np.float32)
                 
                 # Store
                 final_video_ids.append(stem) # Use stem as ID
                 final_features.append(data.tolist()) # List<List<float>>
                 
        # 3. Create Arrow
        print("Constructing Arrow Table...")
        col_ids = pa.array(final_video_ids, type=pa.string())
        col_features = pa.array(final_features) # Infer type
        
        table = pa.Table.from_arrays(
            [col_ids, col_features],
            names=["video_id", "features"]
        )
        
        # 4. Write
        print(f"Writing to {output_path}...")
        with pa.OSFile(str(output_path), 'wb') as sink:
            with pa.RecordBatchFileWriter(sink, table.schema) as writer:
                writer.write_table(table)
        
        # 5. Manifest
        meta = {
            "splits_included": target_splits,
            "num_samples": len(final_video_ids),
            "feature_dim": self.num_kp * 3
        }
        self.save_manifest(meta)
        
        return output_path
