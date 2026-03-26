import os
import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pandas as pd
from tqdm import tqdm

def analyze_visibility(arrow_path):
    print(f"Analyzing visibility in {arrow_path}...")
    
    with pa.memory_map(arrow_path, 'r') as source:
        table = ipc.open_file(source).read_all()
    
    num_samples = len(table)
    
    # Landmark indices for mediapipe86
    L_SHOULDER = 0
    R_SHOULDER = 1
    L_HIP = 6
    R_HIP = 7
    
    # Channel indices
    VIS_CHANNEL = 6
    
    stats = {
        'l_shoulder_visible': 0,
        'r_shoulder_visible': 0,
        'l_hip_visible': 0,
        'r_hip_visible': 0,
        'both_shoulders_visible': 0,
        'both_hips_visible': 0,
        'torso_complete': 0, # All 4 visible
        'total_frames': 0
    }
    
    shoulder_widths = []
    torso_heights = []
    
    for i in tqdm(range(num_samples)):
        # keypoints is flat: T * 86 * 7
        kp_raw = table.column("keypoints")[i].as_buffer()
        shape = table.column("shape")[i].as_py() # [T, 86, 7]
        T, V, C = shape
        
        kp = np.frombuffer(kp_raw, dtype=np.float32).reshape(T, V, C)
        
        stats['total_frames'] += T
        
        # Check visibility for each frame
        # We define "visible" as vis > 0.5
        l_sh_vis = kp[:, L_SHOULDER, VIS_CHANNEL] > 0.5
        r_sh_vis = kp[:, R_SHOULDER, VIS_CHANNEL] > 0.5
        l_hp_vis = kp[:, L_HIP, VIS_CHANNEL] > 0.5
        r_hp_vis = kp[:, R_HIP, VIS_CHANNEL] > 0.5
        
        stats['l_shoulder_visible'] += np.sum(l_sh_vis)
        stats['r_shoulder_visible'] += np.sum(r_sh_vis)
        stats['l_hip_visible'] += np.sum(l_hp_vis)
        stats['r_hip_visible'] += np.sum(r_hp_vis)
        
        both_sh = l_sh_vis & r_sh_vis
        both_hp = l_hp_vis & r_hp_vis
        all_4 = both_sh & both_hp
        
        stats['both_shoulders_visible'] += np.sum(both_sh)
        stats['both_hips_visible'] += np.sum(both_hp)
        stats['torso_complete'] += np.sum(all_4)
        
        # Calculate robust distances for frames where points are visible
        # Shoulders (Width)
        sh_valid = kp[both_sh]
        if len(sh_valid) > 0:
            # (T_valid, 3)
            dist = np.linalg.norm(sh_valid[:, L_SHOULDER, :2] - sh_valid[:, R_SHOULDER, :2], axis=1)
            shoulder_widths.append(np.median(dist))
            
        # Torso Height (Neck to Mid-Hip)
        torso_valid = kp[all_4]
        if len(torso_valid) > 0:
            neck = (torso_valid[:, L_SHOULDER, :2] + torso_valid[:, R_SHOULDER, :2]) / 2.0
            mid_hp = (torso_valid[:, L_HIP, :2] + torso_valid[:, R_HIP, :2]) / 2.0
            dist = np.linalg.norm(neck - mid_hp, axis=1)
            torso_heights.append(np.median(dist))

    # Calculate percentages
    total = stats['total_frames']
    print(f"\n--- Visibility Stats (Total Frames: {total}) ---")
    print(f"L Shoulder: {stats['l_shoulder_visible']/total*100:.1f}%")
    print(f"R Shoulder: {stats['r_shoulder_visible']/total*100:.1f}%")
    print(f"L Hip:      {stats['l_hip_visible']/total*100:.1f}%")
    print(f"R Hip:      {stats['r_hip_visible']/total*100:.1f}%")
    print(f"Both Shoulders: {stats['both_shoulders_visible']/total*100:.1f}%")
    print(f"Both Hips:      {stats['both_hips_visible']/total*100:.1f}%")
    print(f"Torso Complete: {stats['torso_complete'] / total * 100:.1f}%")
    
    # Sample-level stats
    print(f"\nSamples with ANY hip visibility: {len(torso_heights)} / {num_samples} ({len(torso_heights)/num_samples*100:.1f}%)")
    print(f"Samples with ANY shoulder visibility: {len(shoulder_widths)} / {num_samples} ({len(shoulder_widths)/num_samples*100:.1f}%)")

if __name__ == "__main__":
    val_path = "G:/PythonProjects/_for_classes/Sign2TextAI/data/training_ready/asl_citizen_arrow/asl_citizen_val.arrow"
    analyze_visibility(val_path)
