
import os
import glob
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from rich.progress import track
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
import traceback

from src.data.processors.base import AbstractProcessor
from src.data.constants import SELECTED_INDICES
from src.core.config import ProcessorConfig

# Attempt to import mediapipe
try:
    import mediapipe as mp
except ImportError:
    mp = None

# Config imports for top-level function
import cv2

# Setup Logger for errors
error_logger = logging.getLogger("data_extraction_errors")
error_logger.setLevel(logging.ERROR)
# We will set handler in process() to ensure directory exists

def process_video_wrapper(args: Tuple[Path, Path, List[int]]) -> str:
    """
    Top-level wrapper for multiprocessing.
    Args:
        args: (video_path, output_path, selected_indices)
    Returns:
        video_id or error message
    """
    video_path, output_path, selected_indices = args
    
    try:
        if not video_path.exists():
            return f"MISSING: {video_path}"
            
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
             return f"OPEN_FAIL: {video_path}"

        frames_data = []
        
        # Initialize MediaPipe per process/thread
        # Note: MediaPipe solutions should be created/destroyed per usage or carefully managed.
        # In multiprocessing, each process gets its own instance.
        with mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True
        ) as holistic:
            while cap.isOpened():
                success, image = cap.read()
                if not success:
                    break
                
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = holistic.process(image_rgb)
                
                # Copy-paste of extraction logic from previous class method
                # This duplication is annoying but necessary for clean pickling without deps on 'self'
                
                def get_landmarks(landmarks, count):
                    if landmarks:
                        return [[lm.x, lm.y, lm.z] for lm in landmarks.landmark]
                    else:
                        return [[0.0, 0.0, 0.0] for _ in range(count)]

                pose = get_landmarks(results.pose_landmarks, 33)
                face = get_landmarks(results.face_landmarks, 468)
                lh = get_landmarks(results.left_hand_landmarks, 21)
                rh = get_landmarks(results.right_hand_landmarks, 21)
                
                full_frame = pose + face + lh + rh 
                full_np = np.array(full_frame, dtype=np.float32)
                selected = full_np[selected_indices]
                frames_data.append(selected.flatten())

        cap.release()
        
        if not frames_data:
            return f"EMPTY: {video_path}"
            
        cols = [f"f{i}" for i in range(len(frames_data[0]))]
        df_out = pd.DataFrame(frames_data, columns=cols)
        table = pa.Table.from_pandas(df_out)
        pq.write_table(table, output_path)
        
        return "SUCCESS"

    except Exception as e:
        # Return the error to main process for logging
        return f"ERROR: {video_path} | {str(e)} | {traceback.format_exc()}"


class ASLCitizenProcessor(AbstractProcessor):
    def __init__(self, config: ProcessorConfig):
        super().__init__(Path(config.keypoints_export_path).parent)
        self.config = config
        self.raw_path = Path(config.raw_path)
        self.keypoints_path = Path(config.keypoints_export_path)
        self.keypoints_path.mkdir(parents=True, exist_ok=True)
        
        self.selected_indices = SELECTED_INDICES
        self.num_kp = len(self.selected_indices)

        # Setup Logging
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "data_extraction_errors.log")
        formatter = logging.Formatter('%(asctime)s - %(message)s')
        file_handler.setFormatter(formatter)
        error_logger.addHandler(file_handler)

    def extract_keypoints(self) -> None:
        """
        Stage 1: Multiprocessed Extraction
        """
        if mp is None:
            raise ImportError("MediaPipe is not installed.")

        # 1. Gather Videos
        splits_dir = self.raw_path / "splits"
        unique_videos = set()
        for split in ["train", "test", "val"]:
            csv = splits_dir / f"{split}.csv"
            if csv.exists():
                unique_videos.update(pd.read_csv(csv)["Video file"].tolist())
        
        videos_list = list(unique_videos)
        print(f"Found {len(videos_list)} unique videos.")
        
        # 2. Prepare Work
        videos_dir = self.raw_path / "videos"
        tasks = []
        
        for video_file in videos_list:
            stem = Path(video_file).stem
            output_file = self.keypoints_path / f"{stem}.parquet"
            input_path = videos_dir / video_file
            
            if output_file.exists() and not self.config.rerun_extraction:
                continue
                
            tasks.append((input_path, output_file, self.selected_indices))

        if not tasks:
            print("All video keypoints already exist.")
            return

        print(f"Processing {len(tasks)} videos with {self.config.mediapipe_workers} workers...")

        # 3. Execute
        with ProcessPoolExecutor(max_workers=self.config.mediapipe_workers) as executor:
            # Submit all
            futures = {executor.submit(process_video_wrapper, t): t[0] for t in tasks}
            
            # Progress Bar
            for future in tqdm(as_completed(futures), total=len(tasks), desc="Extracting"):
                result = future.result()
                if result != "SUCCESS":
                    # Log error
                    error_logger.error(result)

    def process(self, output_filename: str = "asl_citizen.arrow") -> Path:
        """
        Stage 2: Conversion (Sequential - IO bound, usually fast enough)
        """
        output_path = self.output_dir / output_filename
        
        if output_path.exists() and not self.config.rerun_conversion:
             print(f"Dataset {output_path} already exists. Skipping conversion.")
             return output_path

        splits_dir = self.raw_path / "splits"
        target_splits = self.config.merge_splits
        
        print(f"Merging splits: {target_splits}")
        
        final_video_ids = []
        final_features = []
        final_labels = []
        
        for split in target_splits:
             csv_path = splits_dir / f"{split}.csv"
             if not csv_path.exists():
                 continue
             
             df = pd.read_csv(csv_path)
             
             for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Loading {split}"):
                 video_file = row['Video file']
                 gloss = str(row['Gloss']).lower() # Extract Gloss and Lowercase
                 
                 stem = Path(video_file).stem
                 pq_path = self.keypoints_path / f"{stem}.parquet"
                 
                 if not pq_path.exists():
                     continue
                 
                 try:
                     table = pq.read_table(pq_path)
                     data = table.to_pandas().to_numpy(dtype=np.float32)
                     final_video_ids.append(stem)
                     final_features.append(data.tolist())
                     final_labels.append(gloss) # Store label
                 except Exception as e:
                     error_logger.error(f"ARROW CONVERSION ERROR: {pq_path} | {e}")
                 
        print("Constructing Arrow Table...")
        col_ids = pa.array(final_video_ids, type=pa.string())
        col_features = pa.array(final_features)
        col_text = pa.array(final_labels, type=pa.string()) # Text Column
        
        table = pa.Table.from_arrays(
            [col_ids, col_features, col_text],
            names=["video_id", "features", "text"]
        )
        
        print(f"Writing to {output_path}...")
        with pa.OSFile(str(output_path), 'wb') as sink:
            with pa.RecordBatchFileWriter(sink, table.schema) as writer:
                writer.write_table(table)
        
        meta = {
            "splits_included": target_splits,
            "num_samples": len(final_video_ids),
            "feature_dim": self.num_kp * 3
        }
        self.save_manifest(meta)
        
        return output_path
