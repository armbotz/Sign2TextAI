import argparse
import pandas as pd
from pathlib import Path
from .config import load_config
from .viz import create_debug_video
import logging
import sys

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def verify_video(video_stem: str, config_path: str):
    cfg = load_config(config_path)
    
    # 1. Find the video file
    import glob
    video_files = glob.glob(cfg.videos_glob_pattern)
    video_path = None
    for f in video_files:
        if Path(f).stem == video_stem:
            video_path = Path(f)
            break
            
    if not video_path:
        logger.error(f"Could not find video file for {video_stem}")
        return

    # 2. Find the parquet file
    parquet_path = cfg.keypoints_dir / f"{video_stem}.parquet"
    if not parquet_path.exists():
        logger.error(f"Parquet file not found: {parquet_path}")
        return

    logger.info(f"Verifying {video_stem}...")
    logger.info(f"Video: {video_path}")
    logger.info(f"Parquet: {parquet_path}")

    # 3. Read Parquet
    try:
        df = pd.read_parquet(parquet_path)
    except Exception as e:
        logger.error(f"Failed to read parquet: {e}")
        return

    logger.info(f"Loaded {len(df)} rows from Parquet.")

    # 4. Convert to list of dicts for viz
    # Pandas reads nested structs as dictionaries, which is compatible with viz.py
    landmarks = df.to_dict('records')

    # 5. Generate Overlay
    out_path = cfg.overlays_dir / f"{video_stem}_verified.mp4"
    logger.info(f"Generating verification video at {out_path}")
    
    create_debug_video(video_path, landmarks, out_path)
    logger.info("Verification complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify ASL Pipeline 2.0 Parquet Output")
    parser.add_argument("--video", required=True, help="Video stem name (filename without extension)")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()
    
    verify_video(args.video, args.config)
