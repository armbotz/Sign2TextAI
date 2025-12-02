import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
from pathlib import Path
import pyarrow.parquet as pq

VIDEO_PATH = r"G:\PythonProjects\_for_classes\Sign2TextAI\data\How2Sign\val_raw_videos\raw_videos\_2FBDaOPYig-3-rgb_front.mp4"
PARQUET_PATH = r"G:\PythonProjects\_for_classes\Sign2TextAI\data\keypoints2\val_video_keypoints\_2FBDaOPYig-3-rgb_front.parquet"

def verify():
    print(f"Loading Parquet: {PARQUET_PATH}")
    table = pq.read_table(PARQUET_PATH)
    df = table.to_pandas()
    
    # Index by frame for fast lookup
    parquet_data = {}
    for _, row in df.iterrows():
        parquet_data[row['frame_index']] = row['pose']

    print(f"Loaded {len(parquet_data)} frames from parquet.")

    print("Initializing MediaPipe Pose...")
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_idx = 0
    
    errors_x = []
    errors_y = []
    errors_z = []
    
    comparisons = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Note: Pipeline config says do_resize: False, so we use original frame
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = pose.process(frame_rgb)
        
        if frame_idx in parquet_data:
            stored_pose = parquet_data[frame_idx]
            
            # Check if stored pose is empty
            if len(stored_pose) == 0:
                if results.pose_landmarks:
                    print(f"Frame {frame_idx}: Mismatch! Stored is empty, but New found landmarks.")
                else:
                    # Both empty, match.
                    pass
            elif not results.pose_landmarks:
                print(f"Frame {frame_idx}: Mismatch! Stored has data, but New found None.")
            else:
                # Both have data, compare points
                current_lms = results.pose_landmarks.landmark
                
                # Pose has 33 landmarks
                for i in range(33):
                    stored_pt = stored_pose[i]
                    curr_pt = current_lms[i]
                    
                    errors_x.append(abs(stored_pt['x'] - curr_pt.x))
                    errors_y.append(abs(stored_pt['y'] - curr_pt.y))
                    errors_z.append(abs(stored_pt['z'] - curr_pt.z))
                
                comparisons += 1
                
        frame_idx += 1

    cap.release()
    pose.close()
    
    if comparisons == 0:
        print("No common frames found to compare!")
        return

    print(f"\n--- Verification Results ({comparisons} frames compared) ---")
    print(f"Max Error X: {np.max(errors_x):.6f}")
    print(f"Max Error Y: {np.max(errors_y):.6f}")
    print(f"Max Error Z: {np.max(errors_z):.6f}")
    
    print(f"Mean Error X: {np.mean(errors_x):.6f}")
    print(f"Mean Error Y: {np.mean(errors_y):.6f}")
    print(f"Mean Error Z: {np.mean(errors_z):.6f}")
    
    # Threshold for "Pass"
    # Floating point differences + internal non-determinism might cause small deviations
    # But they should be very small (< 1e-4 usually)
    if np.mean(errors_x) < 1e-5 and np.mean(errors_y) < 1e-5:
        print("\n✅ PASSED: Pose model output matches Holistic output.")
    else:
        print("\n❌ FAILED: Significant difference detected.")

if __name__ == "__main__":
    verify()
