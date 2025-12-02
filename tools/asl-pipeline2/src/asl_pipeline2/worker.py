import os
# Aggressive log suppression (must be at top of worker too for spawned processes)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['ABSL_LOG_THRESHOLD'] = '3'

import time
import logging
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from tqdm import tqdm

try:
    from .config import Config
    from .mediapipe_wrapper import MediaPipeWrapper
    from .writer import ParquetWriter
except ImportError:
    from config import Config
    from mediapipe_wrapper import MediaPipeWrapper
    from writer import ParquetWriter

logger = logging.getLogger(__name__)

# Global instance for persistent worker
_MP_WRAPPER = None
_CONFIG = None
_QUEUE = None

def worker_init(config: Config, queue: Any = None):
    """Initializer for multiprocessing pool workers."""
    global _MP_WRAPPER, _CONFIG, _QUEUE
    _CONFIG = config
    _QUEUE = queue
    
    # Initialize MediaPipe once per worker process
    try:
        _MP_WRAPPER = MediaPipeWrapper(
            min_detection_confidence=config.processing.get('min_detection_confidence', 0.5),
            min_tracking_confidence=config.processing.get('min_tracking_confidence', 0.5)
        )
    except Exception as e:
        logger.error(f"Failed to initialize MediaPipe in worker: {e}")
        raise

def run_inference_on_video(video_path: Path, config: Config, show_progress: bool = False) -> Tuple[List[Dict[str, Any]], Tuple[int, int]]:
    """
    Runs MediaPipe inference on a video file.
    Uses the global _MP_WRAPPER if available (worker mode), or creates one (test mode).
    """
    global _MP_WRAPPER, _QUEUE
    
    # Handle test mode (no global init)
    local_wrapper = None
    if _MP_WRAPPER is None:
        local_wrapper = MediaPipeWrapper(
            min_detection_confidence=config.processing.get('min_detection_confidence', 0.5),
            min_tracking_confidence=config.processing.get('min_tracking_confidence', 0.5)
        )
        wrapper = local_wrapper
    else:
        wrapper = _MP_WRAPPER
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error(f"Failed to open video: {video_path}")
        if local_wrapper: local_wrapper.close()
        return [], (0, 0)

    # Get original dims and frame count
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Resolution cap
    do_resize = config.processing.get('do_resize', True)
    max_dim = config.processing.get('resolution_cap', 256)
    
    all_rows = []
    frame_idx = 0
    
    # Profiling stats
    t_read = 0.0
    t_resize = 0.0
    t_infer = 0.0
    
    pbar = tqdm(total=total_frames, desc=f"Processing {video_path.name}", unit="frame") if show_progress else None
    
    start_total = time.time()
    frames_since_update = 0
    
    while True:
        t0 = time.time()
        ret, frame = cap.read()
        t_read += (time.time() - t0)
        
        if not ret:
            break
            
        # Resize maintaining aspect ratio
        t0 = time.time()
        if do_resize:
            h, w = frame.shape[:2]
            scale = min(max_dim / h, max_dim / w)
            if scale < 1.0:
                new_w = int(w * scale)
                new_h = int(h * scale)
                frame = cv2.resize(frame, (new_w, new_h))
        t_resize += (time.time() - t0)
            
        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Inference
        t0 = time.time()
        # Process returns a dict with keys 'pose', 'face', 'left_hand', 'right_hand'
        # each containing a list of landmarks
        frame_data = wrapper.process(frame_rgb, frame_idx)
        t_infer += (time.time() - t0)
        
        # Add timestamp (seconds)
        # fps might be 0 if unknown, handle gracefully
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps > 0:
            frame_data['timestamp'] = frame_idx / fps
        else:
            frame_data['timestamp'] = 0.0
        
        all_rows.append(frame_data)
        
        frame_idx += 1
        frames_since_update += 1
        
        if pbar:
            pbar.update(1)
        
        # Batch update queue
        if _QUEUE is not None and frames_since_update >= 30:
            _QUEUE.put(frames_since_update)
            frames_since_update = 0
            
    # Flush remaining frames
    if _QUEUE is not None and frames_since_update > 0:
        _QUEUE.put(frames_since_update)
            
    if pbar:
        pbar.close()
        
    cap.release()
    if local_wrapper:
        local_wrapper.close()
    
    total_time = time.time() - start_total
    if total_time > 0:
        fps = frame_idx / total_time
        # Only log timing in debug or test mode to reduce spam in full run
        if show_progress: 
            logger.info(f"Finished {video_path.name}: {frame_idx} frames in {total_time:.2f}s ({fps:.2f} fps)")
            logger.info(f"  Timing: Read={t_read:.2f}s, Resize={t_resize:.2f}s, Infer={t_infer:.2f}s")
    
    return all_rows, (orig_w, orig_h)

def process_video_task(video_path: Path) -> Tuple[str, int]:
    """
    Worker task: Process video and write to Parquet.
    Returns (video_name, number of frames processed).
    """
    global _CONFIG
    if _CONFIG is None:
        raise RuntimeError("Worker not initialized with config!")
        
    try:
        # We don't pass config here because it's global, but run_inference needs it
        # Actually run_inference uses the wrapper which is already configured.
        # But it needs config for resize params.
        rows, _ = run_inference_on_video(video_path, _CONFIG)
        
        if not rows:
            logger.warning(f"No landmarks found for {video_path}")
            return (video_path.name, 0)
            
        writer = ParquetWriter(_CONFIG.keypoints_dir)
        writer.write_video_data(video_path.stem, rows)
        return (video_path.name, len(rows))
        
    except Exception as e:
        logger.exception(f"Error processing {video_path}: {e}")
        return (video_path.name, 0)

