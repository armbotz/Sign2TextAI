import pyarrow.parquet as pq
import pandas as pd
import numpy as np
from pathlib import Path

# Path to a generated parquet file
PARQUET_PATH = r"G:\PythonProjects\_for_classes\Sign2TextAI\data\keypoints2\train_video_keypoints\BOAuIAm-p_A-8-rgb_front.parquet"

def inspect():
    print(f"Inspecting: {PARQUET_PATH}")
    if not Path(PARQUET_PATH).exists():
        print("File not found! Please check the path.")
        return

    table = pq.read_table(PARQUET_PATH)
    df = table.to_pandas()
    
    print(f"Loaded {len(df)} frames.")
    
    # Check first frame
    first_pose = df.iloc[0]['pose']
    if len(first_pose) == 0:
        print("First frame has no pose data.")
    else:
        print("First frame pose keys:", first_pose[0].keys())
        if 'visibility' not in first_pose[0]:
            print("X 'visibility' key NOT found in pose data!")
            return
        else:
            print("V 'visibility' key found.")

    # Collect visibility stats for a few landmarks
    # Landmark 0 (Nose), 11 (Left Shoulder), 15 (Left Wrist), 23 (Left Hip)
    target_indices = [0, 11, 15, 23]
    vis_data = {i: [] for i in target_indices}
    
    for _, row in df.iterrows():
        pose = row['pose']
        if len(pose) == 0:
            continue
            
        for idx in target_indices:
            if idx < len(pose):
                vis_data[idx].append(pose[idx]['visibility'])

    print("\n--- Visibility Statistics ---")
    for idx, values in vis_data.items():
        if not values:
            print(f"Landmark {idx}: No data")
            continue
            
        v_min = np.min(values)
        v_max = np.max(values)
        v_mean = np.mean(values)
        v_std = np.std(values)
        
        print(f"Landmark {idx}: Min={v_min:.4f}, Max={v_max:.4f}, Mean={v_mean:.4f}, Std={v_std:.4f}")
        
        if v_std > 0:
            print(f"  -> Varies (Range: {v_max - v_min:.4f})")
        else:
            print(f"  -> Constant (Value: {v_mean:.4f})")

if __name__ == "__main__":
    inspect()
