
import os
# Aggressive log suppression must be before imports
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['ABSL_LOG_THRESHOLD'] = '3'

import glob
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from rich.progress import track
from tqdm import tqdm
from multiprocessing import Pool, current_process
import logging
import traceback
import cv2

from src.data.processors.base import AbstractProcessor
from src.data.constants import SELECTED_INDICES
from src.core.config import ProcessorConfig

from multiprocessing import Pool, current_process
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

# Setup Logger for errors
error_logger = logging.getLogger("data_extraction_errors")
error_logger.setLevel(logging.ERROR)

# Global worker state
_MP_HOLISTIC = None

def worker_init():
    """Initialize MediaPipe Holistic once per worker process."""
    global _MP_HOLISTIC
    # Configure logs to be silent
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['GLOG_minloglevel'] = '3'
    os.environ['ABSL_LOG_THRESHOLD'] = '3'
    
    _MP_HOLISTIC = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    # print(f"Worker {current_process().name} initialized MediaPipe.")

# Schema Definition (Legacy Format)
LANDMARK_STRUCT = pa.struct([
    ('x', pa.float16()),
    ('y', pa.float16()),
    ('z', pa.float16())
])

POSE_LANDMARK_STRUCT = pa.struct([
    ('x', pa.float16()),
    ('y', pa.float16()),
    ('z', pa.float16()),
    ('visibility', pa.float16())
])

PARQUET_SCHEMA = pa.schema([
    ('frame_index', pa.uint32()),
    ('timestamp', pa.float32()),
    ('pose', pa.list_(POSE_LANDMARK_STRUCT)),
    ('face', pa.list_(LANDMARK_STRUCT)),
    ('left_hand', pa.list_(LANDMARK_STRUCT)),
    ('right_hand', pa.list_(LANDMARK_STRUCT)),
])

def process_video_wrapper(args):
    """
    Worker function to process a single video using the persistent holistic model.
    Outputs structured Parquet files.
    """
    video_path, output_path = args
    global _MP_HOLISTIC
    
    if _MP_HOLISTIC is None:
        return f"ERROR: Worker not initialized properly."
        
    try:
        if not video_path.exists():
            return f"MISSING: {video_path}"
            
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
             return f"OPEN_FAIL: {video_path}"

        rows = []
        frame_idx = 0
        
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break
            
            # Capture timestamp (ms -> s)
            ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            ts_sec = ts_ms / 1000.0

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = _MP_HOLISTIC.process(image_rgb)
            
            # Structured Data Construction
            frame_data = {
                'frame_index': frame_idx,
                'timestamp': ts_sec,
                'pose': [],
                'face': [],
                'left_hand': [],
                'right_hand': []
            }

            def extract(landmarks, key, include_visibility=False):
                if landmarks:
                    for lm in landmarks.landmark:
                        data = {'x': lm.x, 'y': lm.y, 'z': lm.z}
                        if include_visibility:
                            data['visibility'] = getattr(lm, 'visibility', 0.0)
                        frame_data[key].append(data)

            extract(results.pose_landmarks, 'pose', include_visibility=True)
            extract(results.face_landmarks, 'face')
            extract(results.left_hand_landmarks, 'left_hand')
            extract(results.right_hand_landmarks, 'right_hand')
            
            rows.append(frame_data)
            frame_idx += 1
            
        cap.release()
        
        if not rows:
            return f"EMPTY: {video_path}"
            
        # Write Structured Parquet
        table = pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA)
        pq.write_table(table, output_path, compression='ZSTD')
        
        return "SUCCESS"

    except Exception as e:
        return f"ERROR: {video_path} | {str(e)} | {traceback.format_exc()}"

class ASLCitizenProcessor(AbstractProcessor):
    def __init__(self, config: ProcessorConfig):
        # We must pass a Path object to super().__init__
        export_path = Path(config.keypoints_export_path)
        super().__init__(export_path.parent)
        
        self.config = config
        self.raw_path = Path(config.raw_path)
        self.keypoints_path = export_path
        self.keypoints_path.mkdir(parents=True, exist_ok=True)
        
        # We still use these constants for FILTERING later, but not for extraction
        self.selected_indices = SELECTED_INDICES
        self.num_kp = len(self.selected_indices)

    def extract_keypoints(self) -> None:
        """
        Stage 1: Multiprocessed Extraction (FULL Data Retention, Structured)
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
                
            tasks.append((input_path, output_file)) 

        if not tasks:
            print("All video keypoints already exist.")
            return

        print(f"Processing {len(tasks)} videos with {self.config.mediapipe_workers} workers (Persistent)...")

        # 3. Execute
        with Pool(processes=self.config.mediapipe_workers, initializer=worker_init) as pool:
            results = list(tqdm(pool.imap_unordered(process_video_wrapper, tasks, chunksize=20), total=len(tasks), desc="Extracting"))
            
            for res in results:
                if res != "SUCCESS":
                    error_logger.error(res)

    def process(self, splits: List[str] = None, output_filename: str = None) -> Path:
        """
        Stage 2: Conversion (Structure -> Flat Arrow)
        Args:
            splits: List of splits to include (e.g. ['train', 'test'])
            output_filename: Name of the output arrow file
        """
        # Default behavior from config if args not provided
        target_splits = splits if splits else self.config.merge_splits
        out_name = output_filename if output_filename else "asl_citizen.arrow"
        output_path = self.output_dir / out_name
        
        if output_path.exists() and not self.config.rerun_conversion:
             print(f"Dataset {output_path} already exists. Skipping conversion.")
             return output_path

        splits_dir = self.raw_path / "splits"
        print(f"Merging splits: {target_splits} -> {output_path}")
        
        final_video_ids = []
        final_features = []
        final_labels = []
        final_splits = [] 
        
        for split in target_splits:
             csv_path = splits_dir / f"{split}.csv"
             if not csv_path.exists():
                 continue
             
             df = pd.read_csv(csv_path)
             
             for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Loading {split}"):
                 video_file = row['Video file']
                 gloss = str(row['Gloss']).lower()
                 
                 stem = Path(video_file).stem
                 pq_path = self.keypoints_path / f"{stem}.parquet"
                 
                 if not pq_path.exists():
                     continue
                 
                 try:
                     table = pq.read_table(pq_path)
                     pylist = table.to_pylist() 
                     
                     video_frames = []
                     
                     # Pre-calculate coordinate indices from landmark indices
                     # self.selected_indices are Landmark Indices (0..542)
                     # We want Coordinate Indices (0..1628)
                     # flat[i] is x if i%3=0, y if i%3=1, z if i%3=2
                     coord_indices = []
                     for idx in self.selected_indices:
                         coord_indices.extend([idx*3, idx*3+1, idx*3+2])
                     coord_indices = np.array(coord_indices)
                     
                     for frame in pylist:
                         def extract_coords(landmarks, expected_count):
                             if not landmarks:
                                 return [[0.0, 0.0, 0.0] for _ in range(expected_count)]
                             return [[lm['x'], lm['y'], lm['z']] for lm in landmarks]

                         pose = extract_coords(frame['pose'], 33)
                         face = extract_coords(frame['face'], 468)
                         lh = extract_coords(frame['left_hand'], 21)
                         rh = extract_coords(frame['right_hand'], 21)
                         
                         full_frame = pose + face + lh + rh # List of [x,y,z]
                         
                         full_np = np.array(full_frame, dtype=np.float32) # (543, 3)
                         flat = full_np.flatten() # (1629,)
                         
                         selected = flat[coord_indices]
                         video_frames.append(selected.tolist())
                     
                     if not video_frames:
                         continue
                         
                     final_video_ids.append(stem)
                     final_features.append(video_frames)
                     final_labels.append(gloss)
                     final_splits.append(split)
                     
                 except Exception as e:
                     error_logger.error(f"ARROW CONVERSION ERROR: {pq_path} | {e}")
                 
        print("Constructing Arrow Table...")
        col_ids = pa.array(final_video_ids, type=pa.string())
        col_features = pa.array(final_features) # Inferred type
        col_text = pa.array(final_labels, type=pa.string())
        col_split = pa.array(final_splits, type=pa.string())
        
        table = pa.Table.from_arrays(
            [col_ids, col_features, col_text, col_split],
            names=["video_id", "features", "text", "split"]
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
