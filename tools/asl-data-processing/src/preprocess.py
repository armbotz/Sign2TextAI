import argparse
import logging
import sys
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Any, Tuple
import multiprocessing
import glob

# Fix imports for script execution
try:
    from config import load_config, Config
    from imputation import Imputer
    from feature_selection import FeatureSelector
    from normalization import RotationNormalizer
    from kinematics import Kinematics
except ImportError:
    # Fallback if run as module
    from .config import load_config, Config
    from .imputation import Imputer
    from .feature_selection import FeatureSelector
    from .normalization import RotationNormalizer
    from .kinematics import Kinematics

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Pipeline Version
PIPELINE_VERSION = "3.0"

# Schema for Training Data
TRAIN_SCHEMA = pa.schema([
    ('video_id', pa.string()),
    ('sentence', pa.string()),
    ('keypoints', pa.list_(pa.float32())), # Flattened (T * 92 * 7)
    ('mask', pa.list_(pa.int8())),
    ('length', pa.int32())
])

def load_video_parquet(path: Path) -> pd.DataFrame:
    """Loads raw video parquet file."""
    if not path.exists():
        return None
    return pd.read_parquet(path)

def process_sentence(video_df: pd.DataFrame, start_s: float, end_s: float, target_fps: float = None) -> Dict[str, Any]:
    """Slices and processes a single sentence segment."""
    # Filter by timestamp
    mask = (video_df['timestamp'] >= start_s) & (video_df['timestamp'] < end_s)
    segment = video_df[mask].copy()
    
    if segment.empty:
        return None
        
    segment = segment.sort_values('frame_index')
    
    # Initialize Pipeline Components
    imputer = Imputer()
    selector = FeatureSelector()
    normalizer = RotationNormalizer()
    kinematics = Kinematics(confidence_threshold=0.3)
    
    # Extract Raw Keypoints (x, y, z, visibility)
    # Total 543 landmarks.
    # Pose (33), Face (468), Left (21), Right (21)
    
    raw_timestamps = segment['timestamp'].values
    T_raw = len(segment)
    
    # Optimization: Pre-allocate memory and avoid iterrows/concatenation
    # Shape: (T, 543, 4) -> (x, y, z, vis)
    # Initialize with NaN to allow proper interpolation of missing data
    raw_data = np.full((T_raw, 543, 4), np.nan, dtype=np.float32)
    
    # Get columns as numpy arrays of objects (lists of dicts)
    poses = segment['pose'].values
    faces = segment['face'].values
    lefts = segment['left_hand'].values
    rights = segment['right_hand'].values
    
    # Fast iteration
    for i in range(T_raw):
        # 1. Pose (0-33)
        if len(poses[i]) > 0:
            # We assume standard MediaPipe order. 
            # Using list comprehension or direct loop is faster than generic extract function
            for j, lm in enumerate(poses[i]):
                if j >= 33: break
                raw_data[i, j, 0] = lm.get('x', np.nan)
                raw_data[i, j, 1] = lm.get('y', np.nan)
                raw_data[i, j, 2] = lm.get('z', np.nan)
                raw_data[i, j, 3] = lm.get('visibility', 0.0) # Pose has visibility
        
        # 2. Face (33-501)
        if len(faces[i]) > 0:
            base = 33
            for j, lm in enumerate(faces[i]):
                if j >= 468: break
                idx = base + j
                raw_data[i, idx, 0] = lm.get('x', np.nan)
                raw_data[i, idx, 1] = lm.get('y', np.nan)
                raw_data[i, idx, 2] = lm.get('z', np.nan)
                raw_data[i, idx, 3] = 1.0 # Synthesized visibility
                
        # 3. Left Hand (501-522)
        if len(lefts[i]) > 0:
            base = 501
            for j, lm in enumerate(lefts[i]):
                if j >= 21: break
                idx = base + j
                raw_data[i, idx, 0] = lm.get('x', np.nan)
                raw_data[i, idx, 1] = lm.get('y', np.nan)
                raw_data[i, idx, 2] = lm.get('z', np.nan)
                raw_data[i, idx, 3] = 1.0
                
        # 4. Right Hand (522-543)
        if len(rights[i]) > 0:
            base = 522
            for j, lm in enumerate(rights[i]):
                if j >= 21: break
                idx = base + j
                raw_data[i, idx, 0] = lm.get('x', np.nan)
                raw_data[i, idx, 1] = lm.get('y', np.nan)
                raw_data[i, idx, 2] = lm.get('z', np.nan)
                raw_data[i, idx, 3] = 1.0

    # 1. Impute Missing Data (at Native FPS)
    # We must impute BEFORE resampling to avoid "smearing" zeros (missing data) 
    # into valid data during interpolation, which causes "jumps" or artifacts.
    flat_list = raw_data.reshape(-1).tolist()
    imputed_list = imputer.process(flat_list, T_raw, num_features=543*4)
    imputed_data = np.array(imputed_list).reshape(T_raw, 543, 4)
    
    # 2. Resample / Interpolate to Target FPS
    if target_fps:
        target_times = np.arange(start_s, end_s, 1.0 / target_fps)
        if len(target_times) == 0:
            return None
            
        # Interpolate each feature (x, y, z, vis)
        # Shape: (T_new, 543, 4)
        resampled_data = np.zeros((len(target_times), 543, 4))
        
        # Flatten spatial dims for interpolation: (T, 543*4)
        # Use imputed_data source
        flat_imputed = imputed_data.reshape(len(imputed_data), -1)
        flat_resampled = np.zeros((len(target_times), 543*4))
        
        for i in range(flat_imputed.shape[1]):
            flat_resampled[:, i] = np.interp(target_times, raw_timestamps, flat_imputed[:, i])
            
        current_data = flat_resampled.reshape(-1, 543, 4)
        T = len(target_times)
    else:
        current_data = imputed_data
        T = T_raw
    
    # 2. Feature Selection
    # Selector expects flattened list but we can adapt it or just select manually here since we have structured array
    # Selector.selected_indices is what we need.
    selected_indices = selector.selected_indices # List of 92 indices
    
    # Select: (T, 92, 4)
    selected_data = current_data[:, selected_indices, :]
    
    # Split into Coords (x,y,z) and Confidence
    coords_3d = selected_data[:, :, :3] # (T, 92, 3)
    confidence = selected_data[:, :, 3] # (T, 92)
    
    # 3. Normalization (Rotation Agnostic)
    # Returns (T, 92, 2)
    coords_2d = normalizer.process(coords_3d)
    
    # 4. Kinematics
    # Returns (T, 92, 4) -> [vx, vy, ax, ay]
    kinematic_features = kinematics.compute(coords_2d, confidence)
    
    # 5. Assemble Final Vector
    # [x, y, vx, vy, ax, ay, c]
    # coords_2d: (T, N, 2)
    # kinematic_features: (T, N, 4)
    # confidence: (T, N) -> (T, N, 1)
    
    final_features = np.concatenate([
        coords_2d, 
        kinematic_features, 
        confidence[:, :, np.newaxis]
    ], axis=2) # (T, N, 7)
    
    # Flatten for storage
    flat_final = final_features.flatten().tolist()
    
    # Create Dummy Mask
    all_masks = [1] * T # Simple mask for now

    return {
        'keypoints': flat_final,
        'mask': all_masks,
        'length': T,
        'coords_3d': coords_3d.tolist() # Added for debug validation
    }

def worker_task(args: Tuple[str, pd.DataFrame, Path, float]) -> List[Dict[str, Any]]:
    """Worker function to process all sentences for a single video."""
    video_name, sentences_df, raw_dir, target_fps = args
    
    try:
        pq_path = raw_dir / f"{video_name}.parquet"
        video_df = load_video_parquet(pq_path)
        
        if video_df is None:
            return []
            
        results = []
        for _, row in sentences_df.iterrows():
            start = row['START_REALIGNED']
            end = row['END_REALIGNED']
            sentence = row['SENTENCE']
            video_id = row['VIDEO_ID']
            
            data = process_sentence(video_df, start, end, target_fps)
            if data:
                data['video_id'] = str(video_id)
                data['sentence'] = str(sentence)
                results.append(data)
                
        return results
    except Exception as e:
        logger.error(f"Error processing video {video_name}: {e}")
        return []

class ShardWriter:
    def __init__(self, output_dir: Path, split: str, shard_size_mb: int, target_fps: float = None):
        self.output_dir = output_dir
        self.split = split
        self.shard_size_limit = shard_size_mb * 1024 * 1024
        self.target_fps = target_fps
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.current_buffer = []
        self.current_size = 0
        
        # Feature Selector to get output dim
        self.selector = FeatureSelector()
        self.feature_dim = self.selector.num_selected * 7 # 7 channels
        
        # Find next shard index
        existing = list(self.output_dir.glob(f"{self.split}_data_*.parquet"))
        if existing:
            indices = []
            for p in existing:
                try:
                    idx = int(p.stem.split('_')[-1])
                    indices.append(idx)
                except:
                    pass
            self.shard_idx = max(indices) + 1 if indices else 0
        else:
            self.shard_idx = 0
        
    def add(self, row: Dict[str, Any]):
        self.current_buffer.append(row)
        T = row['length']
        # Update size calculation
        self.current_size += T * (self.feature_dim * 4 + 4)
        
        if self.current_size >= self.shard_size_limit:
            self.flush()
            
    def flush(self):
        if not self.current_buffer:
            return
            
        filename = f"{self.split}_data_{self.shard_idx:04d}.parquet"
        path = self.output_dir / filename
        
        logger.info(f"Writing shard {filename} ({len(self.current_buffer)} samples)...")
        
        table = pa.Table.from_pylist(self.current_buffer, schema=TRAIN_SCHEMA)
        
        # Add metadata
        fps_val = str(self.target_fps) if self.target_fps else "native"
        metadata = {
            b'target_fps': fps_val.encode('utf-8'),
            b'feature_dim': str(self.feature_dim).encode('utf-8'),
            b'pipeline_version': PIPELINE_VERSION.encode('utf-8')
        }
        table = table.replace_schema_metadata(metadata)
        
        pq.write_table(table, path, compression='ZSTD')
        
        self.current_buffer = []
        self.current_size = 0
        self.shard_idx += 1
        
    def close(self):
        self.flush()

def validate_shards(output_dir: Path, split: str, target_fps: float) -> bool:
    """
    Checks if existing shards match the current configuration (FPS and Version).
    Returns True if valid (or empty), False if mismatch (and deletes them).
    """
    shards = list(output_dir.glob(f"{split}_data_*.parquet"))
    if not shards:
        return True
        
    # Check the last shard's metadata
    try:
        schema = pq.read_schema(shards[-1])
        metadata = schema.metadata or {}
        saved_fps = metadata.get(b'target_fps', b'unknown').decode('utf-8')
        saved_version = metadata.get(b'pipeline_version', b'1.0').decode('utf-8')
        
        current_fps = str(target_fps) if target_fps else "native"
        
        is_valid = True
        reason = ""
        
        if saved_fps != current_fps:
            is_valid = False
            reason = f"FPS mismatch ({saved_fps} vs {current_fps})"
        elif saved_version != PIPELINE_VERSION:
            is_valid = False
            reason = f"Version mismatch ({saved_version} vs {PIPELINE_VERSION})"
            
        if not is_valid:
            logger.warning(f"Config mismatch! {reason}.")
            logger.warning("Deleting incompatible shards to restart cleanly...")
            for p in shards:
                p.unlink()
            return False
            
    except Exception as e:
        logger.warning(f"Error checking shard metadata: {e}. Assuming incompatible.")
        for p in shards:
            p.unlink()
        return False
        
    return True

def get_processed_video_ids(output_dir: Path, split: str) -> set:
    """Scans existing shards to find processed video IDs."""
    processed = set()
    shards = list(output_dir.glob(f"{split}_data_*.parquet"))
    
    if not shards:
        return processed
        
    logger.info(f"Scanning {len(shards)} existing shards for resumability...")
    for p in tqdm(shards, desc="Scanning shards"):
        try:
            t = pq.read_table(p, columns=['video_id'])
            ids = t['video_id'].to_pylist()
            processed.update(ids)
        except Exception as e:
            logger.warning(f"Failed to read shard {p}: {e}")
            
    logger.info(f"Found {len(processed)} already processed video IDs.")
    return processed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    
    cfg = load_config(args.config)
    target_fps = cfg.processing.get('target_fps')
    
    # Validate existing shards
    validate_shards(cfg.output_dir, cfg.split, target_fps)
    
    logger.info(f"Loading labels from {cfg.labels_path}")
    df = pd.read_csv(cfg.labels_path, sep='\t')
    
    if cfg.processing.get('limit'):
        limit = int(cfg.processing['limit'])
        logger.info(f"Limiting to first {limit} sentences.")
        df = df.head(limit)
        
    # Resumability
    processed_ids = get_processed_video_ids(cfg.output_dir, cfg.split)
    if processed_ids:
        initial_count = len(df)
        df = df[~df['VIDEO_ID'].astype(str).isin(processed_ids)]
        logger.info(f"Resuming: Skipped {initial_count - len(df)} sentences (already processed). Remaining: {len(df)}")

    if df.empty:
        logger.info("Nothing to process!")
        return

    grouped = df.groupby('VIDEO_NAME')
    
    tasks = []
    for video_name, group in grouped:
        tasks.append((video_name, group, cfg.raw_keypoints_dir, target_fps))
        
    writer = ShardWriter(cfg.output_dir, cfg.split, cfg.processing.get('shard_size_mb', 200), target_fps)
    
    num_workers = cfg.processing.get('num_workers', 4) # Default to 4
    logger.info(f"Starting processing with {num_workers} workers...")
    
    processed_count = 0
    
    with multiprocessing.Pool(num_workers) as pool:
        for batch_results in tqdm(pool.imap_unordered(worker_task, tasks), total=len(tasks), desc="Processing Videos"):
            for res in batch_results:
                writer.add(res)
                processed_count += 1
                
    writer.close()
    logger.info(f"Done. Processed {processed_count} new sentences.")

if __name__ == "__main__":
    # Fix for windows multiprocessing
    multiprocessing.freeze_support()
    main()
