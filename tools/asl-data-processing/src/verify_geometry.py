import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import logging
import sys

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# Constants matching GeometryProcessor
EPSILON = 1e-6

def get_topology():
    """Defines the same topology as GeometryProcessor for independent verification."""
    bones = []
    angle_triplets = []
    
    # A. POSE (0-7)
    # L.Shldr(0), R.Shldr(1), L.Elbow(2), R.Elbow(3), L.Wrist(4), R.Wrist(5), L.Hip(6), R.Hip(7)
    pose_bones = [(0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7)]
    bones.extend(pose_bones)
    
    angle_triplets.extend([(0, 2, 4), (1, 3, 5)]) # Elbows
    
    # B. HANDS
    def add_hand(start):
        chains = [
            [0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], 
            [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]
        ]
        for c in chains:
            gc = [i + start for i in c]
            for i in range(len(gc)-1):
                bones.append((gc[i], gc[i+1]))
            for i in range(1, len(gc)-1):
                angle_triplets.append((gc[i-1], gc[i], gc[i+1]))
                
    add_hand(44) # Left
    add_hand(65) # Right
    
    # Face Indices (Star Topology)
    face_indices = list(range(8, 44))
    
    return bones, angle_triplets, face_indices

def verify_file(path: Path):
    logger.info(f"Verifying {path.name}...")
    df = pd.read_parquet(path)
    
    processed_kps = df['keypoints'].values
    lengths = df['length'].values
    
    bones_def, angles_def, face_indices = get_topology()
    
    # Pre-compute indices
    bone_p = [p for p, c in bones_def]
    bone_c = [c for p, c in bones_def]
    
    ang_p = [p for p, m, c in angles_def]
    ang_m = [m for p, m, c in angles_def]
    ang_c = [c for p, m, c in angles_def]
    
    total_errors = 0
    max_error = 0.0
    
    for i, flat_kps in enumerate(tqdm(processed_kps, leave=False)):
        T = lengths[i]
        # Reshape: (T, Total_Features)
        # Total Features = 804 (602 Std + 202 Geo)
        data = np.array(flat_kps).reshape(T, -1)
        
        # Split Standard vs Geometry
        # Standard: 86 * 7 = 602
        std_feats = data[:, :602]
        geo_feats = data[:, 602:]
        
        # Extract Coords (Col 0, 1 of Standard)
        # Reshape Std to (T, 86, 7)
        std_reshaped = std_feats.reshape(T, 86, 7)
        coords = std_reshaped[:, :, :2] # (T, 86, 2)
        
        # --- RE-COMPUTE GEOMETRY ---
        recomputed_list = []
        
        # 1. Static Bones
        parents = coords[:, bone_p, :]
        children = coords[:, bone_c, :]
        static_bones = children - parents
        recomputed_list.append(static_bones.reshape(T, -1))
        
        # 2. Face Bones (Star)
        face_pts = coords[:, face_indices, :]
        centroid = np.mean(face_pts, axis=1, keepdims=True)
        face_bones = face_pts - centroid
        recomputed_list.append(face_bones.reshape(T, -1))
        
        # 3. Angles
        p_pts = coords[:, ang_p, :]
        m_pts = coords[:, ang_m, :]
        c_pts = coords[:, ang_c, :]
        
        vec1 = m_pts - p_pts
        vec2 = c_pts - m_pts
        
        n1 = np.linalg.norm(vec1, axis=2)
        n2 = np.linalg.norm(vec2, axis=2)
        
        n1 = np.maximum(n1, EPSILON)
        n2 = np.maximum(n2, EPSILON)
        
        dot = np.sum(vec1 * vec2, axis=2)
        sim = np.clip(dot / (n1 * n2), -1.0, 1.0)
        recomputed_list.append(sim)
        
        # 4. Interactions
        rw = coords[:, 65:66, :]
        lw = coords[:, 44:45, :]
        # centroid is (T, 1, 2)
        
        int_ww = rw - lw
        int_rwf = rw - centroid
        int_lwf = lw - centroid
        
        interactions = np.concatenate([int_ww, int_rwf, int_lwf], axis=1)
        recomputed_list.append(interactions.reshape(T, -1))
        
        # Concatenate Recomputed
        recomputed_geo = np.concatenate(recomputed_list, axis=1)
        
        # --- COMPARE ---
        # Stored geo features
        stored_geo = geo_feats
        
        # Determine strictness
        diff = np.abs(stored_geo - recomputed_geo)
        current_max = np.max(diff)
        max_error = max(max_error, current_max)
        
        if current_max > 1e-4:
            logger.error(f"Row {i}: High mismatch error: {current_max}")
            total_errors += 1
            
        # --- SANITY CHECKS ---
        # Check Angles range
        # Angles are at index: Len(Static) + Len(Face) -> End of Angles
        # Static: 46 * 2 = 92
        # Face: 36 * 2 = 72
        # Angles Start: 164. Length: 32.
        angles = stored_geo[:, 164:164+32]
        if np.any(angles < -1.0001) or np.any(angles > 1.0001):
             logger.error(f"Row {i}: Angles out of range [-1, 1]")
             total_errors += 1
             
    logger.info(f"Verification Complete for {path.name}.")
    logger.info(f"Max Absolute Error: {max_error:.2e}")
    if total_errors == 0:
        logger.info("SUCCESS: All checks passed.")
    else:
        logger.error(f"FAILURE: Found {total_errors} errors.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    args = parser.parse_args()
    
    d = Path(args.dir)
    files = list(d.glob("*.parquet"))
    
    if not files:
        logger.error(f"No parquet files in {d}")
        return

    for f in files:
        verify_file(f)

if __name__ == "__main__":
    main()
