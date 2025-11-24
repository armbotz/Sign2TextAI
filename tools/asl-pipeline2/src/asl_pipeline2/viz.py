import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

def create_debug_video(video_path: Path, landmarks: List[Dict[str, Any]], output_path: Path):
    """
    Overlays landmarks on the original video and saves it.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Prepare output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    # Group landmarks by frame
    landmarks_by_frame = {}
    for frame_data in landmarks:
        f_idx = frame_data['frame_index']
        landmarks_by_frame[f_idx] = frame_data
        
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx in landmarks_by_frame:
            data = landmarks_by_frame[frame_idx]
            
            # Helper to draw
            def draw(lms, color, radius):
                for lm in lms:
                    x = int(lm['x'] * width)
                    y = int(lm['y'] * height)
                    cv2.circle(frame, (x, y), radius, color, -1)

            draw(data['pose'], (0, 255, 0), 2)
            draw(data['face'], (255, 255, 255), 1)
            draw(data['left_hand'], (0, 0, 255), 3)
            draw(data['right_hand'], (0, 0, 255), 3)
        
        out.write(frame)
        frame_idx += 1
        
    cap.release()
    out.release()
