import argparse
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm
import glob

def compute_stats(path: Path):
    """Computes stats for a single shard."""
    try:
        table = pq.read_table(path)
        df = table.to_pandas()
        
        # Flatten all keypoints
        all_data = []
        for kps in df['keypoints']:
            all_data.extend(kps)
            
        if not all_data:
            return None
            
        data = np.array(all_data).reshape(-1, 7)
        return data
    except Exception as e:
        print(f"❌ Failed to read {path}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Directory containing processed shards")
    args = parser.parse_args()
    
    files = list(Path(args.dir).glob("*.parquet"))
    print(f"Found {len(files)} shards. Computing global statistics...")
    
    # Global Accumulators
    # We can't load everything into memory.
    # We will compute Min/Max directly.
    # For Mean/Std, we'll use Welford's online algorithm or just sum/sum_sq if N is known.
    # Simple Sum/SumSq approach is sufficient for this scale.
    
    global_min = np.full(7, np.inf)
    global_max = np.full(7, -np.inf)
    global_sum = np.zeros(7)
    global_sq_sum = np.zeros(7)
    total_count = 0
    
    for p in tqdm(files, desc="Scanning Shards"):
        data = compute_stats(p)
        if data is None:
            continue
            
        # Update Min/Max
        batch_min = data.min(axis=0)
        batch_max = data.max(axis=0)
        global_min = np.minimum(global_min, batch_min)
        global_max = np.maximum(global_max, batch_max)
        
        # Update Sums
        global_sum += data.sum(axis=0)
        global_sq_sum += (data ** 2).sum(axis=0)
        total_count += len(data)
        
    if total_count == 0:
        print("No data found!")
        return
        
    # Compute Mean/Std
    mean = global_sum / total_count
    variance = (global_sq_sum / total_count) - (mean ** 2)
    std = np.sqrt(variance)
    
    print("\n" + "="*60)
    print(f"GLOBAL STATISTICS (N={total_count:,} frames)")
    print("="*60)
    print(f"{'Feature':<10} | {'Min':<10} | {'Max':<10} | {'Mean':<10} | {'Std':<10}")
    print("-" * 60)
    
    features = ['X', 'Y', 'VX', 'VY', 'AX', 'AY', 'Conf']
    for i, name in enumerate(features):
        print(f"{name:<10} | {global_min[i]:<10.4f} | {global_max[i]:<10.4f} | {mean[i]:<10.4f} | {std[i]:<10.4f}")
        
    print("="*60)
    
    # Outlier Analysis (Second Pass? No, just use thresholds based on logic)
    # Normalized Coords: Should be roughly -1 to 1 (maybe -2 to 2)
    # Velocity: Should be small (< 0.5)
    # Accel: Should be small (< 1.0)
    
    print("\nOUTLIER ANALYSIS (Threshold-based)")
    
    # We need a second pass to count outliers if we want exact counts.
    # Or we can just define "Extreme" as > 5.0 for coords, > 2.0 for Vel.
    
    outlier_counts = np.zeros(7, dtype=int)
    
    # Thresholds
    # X, Y: > 3.0 (since normalized by torso height, 3.0 is huge)
    # Vel: > 1.0 (normalized units per frame)
    # Acc: > 2.0
    thresholds = [3.0, 3.0, 1.0, 1.0, 2.0, 2.0, 2.0] # Conf doesn't have outlier really
    
    print("Scanning for outliers...")
    for p in tqdm(files, desc="Checking Outliers"):
        data = compute_stats(p)
        if data is None: continue
        
        for i in range(6): # Skip Conf
            # Check absolute value
            count = np.sum(np.abs(data[:, i]) > thresholds[i])
            outlier_counts[i] += count
            
    print("\n" + "="*60)
    print(f"{'Feature':<10} | {'Threshold':<10} | {'Count':<10} | {'%':<10}")
    print("-" * 60)
    for i in range(6):
        pct = (outlier_counts[i] / total_count) * 100
        print(f"{features[i]:<10} | > {thresholds[i]:<8} | {outlier_counts[i]:<10} | {pct:<10.4f}%")
    print("="*60)

if __name__ == "__main__":
    main()
