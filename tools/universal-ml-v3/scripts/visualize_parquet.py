import cv2
import pandas as pd
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path
import mediapipe as mp
import argparse
import sys

# Constants for reconstruction
# Must match SELECTED_INDICES size logic or explicit reconstruction
# We know the constants from src/data/constants.py
# 33 pose + 468 face + 21 left + 21 right = 543 landmarks
# Each has x, y, z (3 coords)
# But we used SELECTED_INDICES to subset them.
# So we need to know WHICH indices map to what to draw them correctly.
# SIMPLIFICATION: Since we flatten everything, and we might have filtered indices, 
# reconstructing the EXACT skeleton connectivity is hard without the index mapping.
#
# HOWEVER, for visual debug, we can just draw dots for every point we have.
# It won't show lines (connections), but it will show if dots align with the body.

def visualize(parquet_path: str, video_path: str, output_path: str):
    print(f"Loading Parquet: {parquet_path}")
    table = pq.read_table(parquet_path)
    # Convert to python list of dicts for easy structured access
    pylist = table.to_pylist()
    data = None # Unused
    
    print(f"Loading Video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error opening video")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    
    
    # Get FPS
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30
    delay = int(1000 / fps)
    
    frame_idx = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Processing {total_frames} frames...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx < len(pylist):
            row = pylist[frame_idx]
            # Row has keys: pose, face, left_hand, right_hand (list of dicts)
            
            def draw_landmarks(landmarks, color=(0, 255, 0)):
                if not landmarks: return
                for lm in landmarks:
                    x, y = lm['x'], lm['y']
                    # Check visibility if exists (for pose)
                    if 'visibility' in lm and lm['visibility'] < 0.5:
                        continue
                        
                    px = int(x * width)
                    py = int(y * height)
                    cv2.circle(frame, (px, py), 1, color, -1)

            # Draw Everything
            draw_landmarks(row['pose'], (0, 255, 0))       # Green Pose
            draw_landmarks(row['face'], (255, 0, 0))       # Blue Face
            draw_landmarks(row['left_hand'], (0, 0, 255))  # Red Left Hand
            draw_landmarks(row['right_hand'], (0, 255, 255)) # Yellow Right Hand

        cv2.imshow('Verification', frame)
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break
            
        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Finished visualization.")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python visualize_parquet.py <parquet_file> <video_file>")
        sys.exit(1)
        
    pq_file = sys.argv[1]
    vid_file = sys.argv[2]
    out_file = str(Path(pq_file).stem) + "_debug.mp4"
    
    visualize(pq_file, vid_file, out_file)
