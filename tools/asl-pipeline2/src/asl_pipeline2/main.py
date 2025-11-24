import os
# Aggressive log suppression must happen before ANY other imports
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['ABSL_LOG_THRESHOLD'] = '3'

import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)
absl.logging.set_stderrthreshold(absl.logging.ERROR)

import argparse
import logging
import multiprocessing
import random
import sys
from pathlib import Path
from tqdm import tqdm

from .config import load_config
from .manifest import ManifestSystem
from .worker import process_video_task, run_inference_on_video, worker_init
from .viz import create_debug_video
from .writer import ParquetWriter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def run_smoke_test(config_path: str):
    """Runs the pipeline on a single random video and generates an overlay."""
    cfg = load_config(config_path)
    
    # Get all input videos (ignoring what's done, we want a random one)
    import glob
    files = glob.glob(cfg.videos_glob_pattern)
    if not files:
        logger.error("No videos found to test!")
        return

    video_path = Path(random.choice(files))
    logger.info(f"Smoke Test: Processing {video_path}")
    
    # Run inference
    landmarks, _ = run_inference_on_video(video_path, cfg, show_progress=True)
    
    if not landmarks:
        logger.error("Smoke Test Failed: No landmarks detected.")
        return

    # Write Parquet for size comparison
    writer = ParquetWriter(cfg.keypoints_dir)
    writer.write_video_data(video_path.stem, landmarks)
    
    parquet_path = cfg.keypoints_dir / f"{video_path.stem}.parquet"
    if parquet_path.exists():
        vid_size = video_path.stat().st_size
        pq_size = parquet_path.stat().st_size
        ratio = vid_size / pq_size if pq_size > 0 else 0
        reduction = (1 - pq_size / vid_size) * 100 if vid_size > 0 else 0
        
        logger.info(f"Compression Stats:")
        logger.info(f"  Video Size:   {vid_size / 1024 / 1024:.2f} MB")
        logger.info(f"  Parquet Size: {pq_size / 1024 / 1024:.2f} MB")
        logger.info(f"  Compression:  {ratio:.1f}x smaller ({reduction:.1f}% reduction)")

    # Create overlay
    out_path = cfg.overlays_dir / f"{video_path.stem}_debug.mp4"
    logger.info(f"Creating overlay at {out_path}")
    create_debug_video(video_path, landmarks, out_path)
    logger.info("Smoke Test Complete.")

import threading
import time
import queue

def monitor_progress(q: multiprocessing.Queue, pbar: tqdm, total_videos: int):
    """
    Monitor thread that reads from the queue and updates the progress bar.
    Also estimates total frames based on average.
    """
    frames_so_far = 0
    
    while True:
        try:
            # Non-blocking get with timeout to allow checking for exit
            inc = q.get(timeout=0.1)
            if inc is None: # Sentinel
                break
                
            frames_so_far += inc
            pbar.update(inc)
            
        except queue.Empty:
            continue
        except Exception:
            break

def main():
    parser = argparse.ArgumentParser(description="ASL Pipeline 2.0")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--test-one", action="store_true", help="Run smoke test on one video")
    args = parser.parse_args()

    if args.test_one:
        run_smoke_test(args.config)
        return

    # Normal Processing
    cfg = load_config(args.config)
    manifest = ManifestSystem(cfg)
    
    todo_files = manifest.scan()
    if not todo_files:
        logger.info("All videos processed!")
        return

    num_workers = cfg.runtime.get('worker_limit', multiprocessing.cpu_count() - 2)
    num_workers = max(1, int(num_workers))
    
    logger.info(f"Starting pool with {num_workers} workers for {len(todo_files)} videos.")
    
    # Prepare args - only video path needed now, config is in initializer
    task_args = [f for f in todo_files]
    
    # Global progress bars
    # We prioritize frames, but we don't know total frames upfront.
    # We'll use a dynamic tqdm for frames.
    
    # Initial guess: 2000 frames per video? 
    # We will update this as we go if we want, or just leave it dynamic.
    # User asked for ETA. ETA needs a total.
    # Let's start with a rough estimate and update it.
    estimated_total = len(todo_files) * 2000 
    pbar_frames = tqdm(total=estimated_total, desc="Total Frames", unit="fr")
    
    total_frames_processed = 0
    videos_done = 0
    total_videos = len(todo_files)
    
    # Manager for IPC
    manager = multiprocessing.Manager()
    progress_queue = manager.Queue()
    
    # Start monitor thread
    monitor_thread = threading.Thread(target=monitor_progress, args=(progress_queue, pbar_frames, total_videos))
    monitor_thread.start()
    
    with multiprocessing.Pool(num_workers, initializer=worker_init, initargs=(cfg, progress_queue)) as pool:
        try:
            # Use imap_unordered
            for video_name, frames_done in pool.imap_unordered(process_video_task, task_args):
                videos_done += 1
                total_frames_processed += frames_done
                # Note: frames are already updated via queue live.
                # We just need to update the ETA/Total estimate.
                
                # Update estimate
                avg_frames = total_frames_processed / videos_done
                new_total = int(avg_frames * total_videos)
                pbar_frames.total = new_total
                pbar_frames.refresh()
                
                # Print status update
                pbar_frames.write(f"[{videos_done}/{total_videos}] Finished {video_name} ({frames_done} frames)")
                
        except KeyboardInterrupt:
            logger.warning("Interrupted by user. Terminating...")
            pool.terminate()
            pool.join()
            sys.exit(1)
        finally:
            # Stop monitor
            progress_queue.put(None)
            monitor_thread.join()
            pbar_frames.close()

    logger.info(f"Processing complete. Total frames: {total_frames_processed}")

if __name__ == "__main__":
    main()
