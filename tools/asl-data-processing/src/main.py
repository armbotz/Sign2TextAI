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
        
    return processed_data

# Global pipeline instance for workers
_pipeline = None

def init_worker(config_dict: Dict[str, Any]):
    global _pipeline
    try:
        _pipeline = Pipeline(config_dict['pipeline'])
    except Exception as e:
        logger.error(f"Failed to initialize pipeline in worker: {e}")
        raise

def worker_task(args):
    video_name, sentences_df, raw_dir = args
    
    global _pipeline
    if _pipeline is None:
        logger.error("Pipeline not initialized in worker!")
        return []
    
    try:
        # Pipeline is already initialized in _pipeline
        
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
            gloss = row.get('GLOSS', None) # Get Gloss
            
            # Target FPS might be in resampling param
            # For now, we ignore target_fps passed to process_sentence if it's handled by pipeline
            # Use global _pipeline
            data = process_sentence(video_df, start, end, _pipeline)
            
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
                
                # Assemble Final Output
                # Standard Features (T, N, C)
                standard_parts = []
                if 'coords_2d' in data:
                    standard_parts.append(data['coords_2d'])
                if 'kinematics' in data:
                    standard_parts.append(data['kinematics'])
                if 'confidence' in data:
                    standard_parts.append(data['confidence'][:, :, np.newaxis])
                
                final_array = None
                
                if standard_parts:
                    # (T, N, 7)
                    standard_feats = np.concatenate(standard_parts, axis=2)
                    T = standard_feats.shape[0]
                    # Flatten to (T, D_standard)
                    final_array = standard_feats.reshape(T, -1)
                
                # Geometry Features (T, D_geo)
                if 'geometry' in data:
                    geo = data['geometry']
                    if final_array is not None:
                        # Concat on feature axis
                        final_array = np.concatenate([final_array, geo], axis=1)
                    else:
                        final_array = geo
                        T = geo.shape[0]
                
                if final_array is not None:
                    flat_final = final_array.flatten().tolist()
                    T = final_array.shape[0]
                    
                    results.append({
                        'video_id': str(video_id),
                        'sentence': str(sentence),
                        'gloss': str(gloss) if gloss else "", # Pass Gloss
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
    # Auto-cleanup old parquet files
    output_dir = cfg.output_dir
    cleanup_pattern = f"{cfg.split}_data_*.parquet"
    logger.info(f"Cleaning up old files in {output_dir} matching {cleanup_pattern}...")
    for old_file in output_dir.glob(cleanup_pattern):
        try:
            old_file.unlink()
        except Exception as e:
            logger.warning(f"Could not delete {old_file}: {e}")
            
    writer = ShardWriter(output_dir, cfg.split, cfg.processing.get('shard_size_mb', 200), target_fps=cfg.processing.get('target_fps'), feature_dim=0)
    
    # Load Data (Prioritize Gloss CSV if available)
    df = None
    if hasattr(cfg, 'paths') and 'gloss_csv' in cfg.paths:
        gloss_path = Path(str(cfg.paths['gloss_csv']).format(data_root=cfg.data_root, split=cfg.split))
        if gloss_path.exists():
            logger.info(f"Loading GLOSS CSV from {gloss_path}")
            df = pd.read_csv(gloss_path) # Comma separated
            
            # Check for missing glosses
            if 'GLOSS' in df.columns:
                missing_gloss = df['GLOSS'].isna() | (df['GLOSS'] == "")
                missing_count = missing_gloss.sum()
                if missing_count > 0:
                     logger.warning(f"WARNING: Found {missing_count} sentences with MISSING GLOSSES. Skipping them.")
                     if 'SENTENCE_ID' in df.columns:
                        logger.warning(f"Examples (ID): {df[missing_gloss]['SENTENCE_ID'].head().tolist()}")
                     
                     df = df[~missing_gloss]
                     logger.info(f"Filtered DataFrame to {len(df)} rows.")
            else:
                 logger.error("GLOSS column missing in Gloss CSV!")
        else:
             logger.warning(f"Gloss CSV configured but not found: {gloss_path}. Fallback to labels_csv.")
    
    if df is None:
        logger.info(f"Loading labels from {cfg.labels_path}")
        df = pd.read_csv(cfg.labels_path, sep='\t')
    
    if cfg.processing.get('limit'):
        limit = int(cfg.processing['limit'])
        df = df.head(limit)
        
    grouped = df.groupby('VIDEO_NAME')
    
    # Prepare args for workers
    tasks = []
    for video_name, group in grouped:
        tasks.append((video_name, group, cfg.raw_keypoints_dir))
        
    num_workers = cfg.processing.get('num_workers', 4)
    config_dict = {'pipeline': cfg.pipeline}
    
    processed_count = 0
    detected_dim = 0
    detected_channels = None
    extra_metadata = {}
    
    # Initialize workers with pipeline config
    with multiprocessing.Pool(num_workers, initializer=init_worker, initargs=(config_dict,)) as pool:
        for batch_results in tqdm(pool.imap_unordered(worker_task, tasks), total=len(tasks)):
            for res in batch_results:
                # Auto-detect dimensions from first sample
                if detected_dim == 0:
                    kps = res['keypoints'] # Flat list
                    T = res['length']
                    if T > 0:
                        detected_dim = len(kps) // T
                        writer.feature_dim = detected_dim
                        
                        # Infer Channels / Structure
                        has_geometry = any(step.get('name') == 'geometry' for step in cfg.pipeline)
                        
                        if has_geometry:
                            # Detect 2D vs 3D based on total dimension
                            # 2D: 86*7 + 202 = 804
                            # 3D: 86*10 + 287 = 1147
                            
                            is_3d = detected_dim > 900
                            
                            if is_3d:
                                lm_dim = 86 * 10 # 860
                                geo_dim = detected_dim - lm_dim # Should be 287
                                channels = ["x", "y", "z", "vx", "vy", "vz", "ax", "ay", "az", "confidence"]
                            else:
                                lm_dim = 602
                                geo_dim = detected_dim - lm_dim # 202
                                channels = ["x", "y", "vx", "vy", "ax", "ay", "confidence"]
                                
                            extra_metadata = {
                                "feature_structure": {
                                    "landmarks": {
                                        "count": 86, 
                                        "dim": lm_dim,
                                        "channels": channels
                                    },
                                    "geometry": {
                                        "dim": geo_dim,
                                        "components": ["static_bones", "face_bones", "angles", "interactions"]
                                    }
                                }
                            }
                            detected_channels = [] # Custom structure
                            logger.info(f"Auto-detected Feature Dim: {detected_dim}. Geometry enabled (3D={is_3d}).")
                        else:
                            # Standard Fallback
                            num_landmarks = detected_dim // 7
                            detected_channels = ["x", "y", "vx", "vy", "ax", "ay", "confidence"]
                            logger.info(f"Auto-detected Feature Dim: {detected_dim} ({num_landmarks} landmarks, 7 channels)")

                writer.add(res)
                processed_count += 1
                
    if detected_channels is not None:
        writer.write_manifest(channels=detected_channels, extra_metadata=extra_metadata)
    else:
        # Fallback if no data
        writer.write_manifest(["x", "y", "vx", "vy", "ax", "ay", "confidence"])
        
    writer.close()
    logger.info(f"Done. Processed {processed_count} sentences.")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
