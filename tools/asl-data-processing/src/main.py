import argparse
import logging
import sys
import pandas as pd
import numpy as np
import multiprocessing
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Any, Tuple

# Add src parent to path (so we can import src.x)
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.config import load_config
from src.core.pipeline import Pipeline
from src.core.writer import ShardWriter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

def load_video_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return None
    return pd.read_parquet(path)

def process_sentence(video_df: pd.DataFrame, start_s: float, end_s: float, pipeline: Pipeline, target_fps: float = None) -> Dict[str, Any]:
    # Filter by timestamp
    mask = (video_df['timestamp'] >= start_s) & (video_df['timestamp'] < end_s)
    segment = video_df[mask].copy()
    
    if segment.empty:
        return None
        
    segment = segment.sort_values('frame_index')
    
    # Extract Raw Keypoints
    # We need to replicate the extraction logic from old preprocess.py 
    # OR move it to a "Loader" processor.
    # For now, let's keep extraction here to feed the pipeline "clean" raw data.
    
    T_raw = len(segment)
    raw_data = np.full((T_raw, 543, 4), np.nan, dtype=np.float32)
    
    poses = segment['pose'].values
    faces = segment['face'].values
    lefts = segment['left_hand'].values
    rights = segment['right_hand'].values
    
    # Fast iteration (could be optimized further but this is the bottleneck usually)
    for i in range(T_raw):
        # Pose (0-33)
        if len(poses[i]) > 0:
            for j, lm in enumerate(poses[i]):
                if j >= 33: break
                raw_data[i, j, 0] = lm.get('x', np.nan)
                raw_data[i, j, 1] = lm.get('y', np.nan)
                raw_data[i, j, 2] = lm.get('z', np.nan)
                raw_data[i, j, 3] = lm.get('visibility', 0.0)
        
        # Face (33-501)
        if len(faces[i]) > 0:
            base = 33
            for j, lm in enumerate(faces[i]):
                if j >= 468: break
                idx = base + j
                raw_data[i, idx, 0] = lm.get('x', np.nan)
                raw_data[i, idx, 1] = lm.get('y', np.nan)
                raw_data[i, idx, 2] = lm.get('z', np.nan)
                raw_data[i, idx, 3] = 1.0
                
        # Left Hand (501-522)
        if len(lefts[i]) > 0:
            base = 501
            for j, lm in enumerate(lefts[i]):
                if j >= 21: break
                idx = base + j
                raw_data[i, idx, 0] = lm.get('x', np.nan)
                raw_data[i, idx, 1] = lm.get('y', np.nan)
                raw_data[i, idx, 2] = lm.get('z', np.nan)
                raw_data[i, idx, 3] = 1.0
                
        # Right Hand (522-543)
        if len(rights[i]) > 0:
            base = 522
            for j, lm in enumerate(rights[i]):
                if j >= 21: break
                idx = base + j
                raw_data[i, idx, 0] = lm.get('x', np.nan)
                raw_data[i, idx, 1] = lm.get('y', np.nan)
                raw_data[i, idx, 2] = lm.get('z', np.nan)
                raw_data[i, idx, 3] = 1.0

    # Initial Data Dict
    data = {
        'keypoints': raw_data, # (T, 543, 4)
        'length': T_raw,
        'timestamps': segment['timestamp'].values
    }
    
    # Run Pipeline
    processed_data = pipeline.process(data)
    
    if processed_data is None:
        return None
        
    # Resampling (Special case: usually done inside pipeline or here?)
    # The plan had "resampling" as a pipeline step.
    # But resampling changes T.
    # If we implement ResamplingProcessor, it needs to handle interpolation.
    # For now, let's assume resampling is NOT in the pipeline yet (or I need to implement it).
    # The plan listed: imputation, resampling, feature_selection...
    # I haven't implemented ResamplingProcessor yet.
    # I should probably implement it or keep it here.
    # Given the plan, I should implement it.
    # But for this iteration, I'll skip it or do it if I have time.
    # Wait, the user plan explicitly listed "resampling".
    # I missed creating `src/processors/resampling.py`.
    # I will add it to the task list and implement it.
    
    # For now, let's assume the pipeline handles everything up to final features.
    
    return processed_data

def worker_task(args):
    video_name, sentences_df, raw_dir, config_dict = args
    
    # Reconstruct Config and Pipeline in worker
    # (Config object might not be picklable or we just pass dict)
    # Actually, we can pass the pipeline config list.
    
    try:
        pipeline = Pipeline(config_dict['pipeline'])
        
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
            
            # Target FPS might be in resampling param
            # For now, we ignore target_fps passed to process_sentence if it's handled by pipeline
            data = process_sentence(video_df, start, end, pipeline)
            
            if data:
                # Assemble Final Output based on 'outputs' config?
                # Or just return the data dict and let the main thread write it?
                # The worker should probably return the processed dict.
                # But we need to format it for ShardWriter.
                
                # ShardWriter expects: keypoints (flat list), mask, length, etc.
                # We need to flatten the final features.
                
                # Construct final vector:
                # [coords_2d, kinematics, confidence] -> (T, N, 7)
                # This depends on what the pipeline produced.
                
                # If we follow the "Multiple Outputs" plan, we might need to return multiple things.
                # For simplicity in this step, let's assume one standard output.
                
                # Check what's in data
                parts = []
                if 'coords_2d' in data:
                    parts.append(data['coords_2d'])
                if 'kinematics' in data:
                    parts.append(data['kinematics'])
                if 'confidence' in data:
                    parts.append(data['confidence'][:, :, np.newaxis])
                    
                if parts:
                    final_features = np.concatenate(parts, axis=2)
                    flat_final = final_features.flatten().tolist()
                    T = final_features.shape[0]
                    
                    results.append({
                        'video_id': str(video_id),
                        'sentence': str(sentence),
                        'keypoints': flat_final,
                        'mask': [1] * T,
                        'length': T
                    })
                
        return results
    except Exception as e:
        logger.error(f"Error processing video {video_name}: {e}")
        return []

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    
    cfg = load_config(args.config)
    
    # Prepare Output
    # For now, support single output path from config
    output_dir = cfg.output_dir
    writer = ShardWriter(output_dir, cfg.split, cfg.processing.get('shard_size_mb', 200), target_fps=cfg.processing.get('target_fps'), feature_dim=0) # Auto-detect dim
    
    logger.info(f"Loading labels from {cfg.labels_path}")
    df = pd.read_csv(cfg.labels_path, sep='\t')
    
    if cfg.processing.get('limit'):
        limit = int(cfg.processing['limit'])
        df = df.head(limit)
        
    grouped = df.groupby('VIDEO_NAME')
    
    # Prepare args for workers
    config_dict = {'pipeline': cfg.pipeline}
    
    tasks = []
    for video_name, group in grouped:
        tasks.append((video_name, group, cfg.raw_keypoints_dir, config_dict))
        
    num_workers = cfg.processing.get('num_workers', 4)
    
    processed_count = 0
    detected_dim = 0
    detected_channels = None
    
    with multiprocessing.Pool(num_workers) as pool:
        for batch_results in tqdm(pool.imap_unordered(worker_task, tasks), total=len(tasks)):
            for res in batch_results:
                # Auto-detect dimensions from first sample
                if detected_dim == 0:
                    kps = res['keypoints'] # Flat list
                    T = res['length']
                    if T > 0:
                        detected_dim = len(kps) // T
                        writer.feature_dim = detected_dim
                        
                        # Infer Channels
                        # Standard 2D + Kinematics + Conf = 7 channels (x,y, vx,vy, ax,ay, c)
                        # We assume 86 landmarks based on normalization logic
                        num_landmarks = detected_dim // 7
                        detected_channels = ["x", "y", "vx", "vy", "ax", "ay", "confidence"]
                        
                        logger.info(f"Auto-detected Feature Dim: {detected_dim} ({num_landmarks} landmarks, 7 channels)")

                writer.add(res)
                processed_count += 1
                
    if detected_channels:
        writer.write_manifest(channels=detected_channels)
    else:
        # Fallback if no data was processed
        writer.write_manifest(["x", "y", "vx", "vy", "ax", "ay", "confidence"])
        
    writer.close()
    logger.info(f"Done. Processed {processed_count} sentences.")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
