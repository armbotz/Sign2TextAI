import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import glob
import multiprocessing

def check_video(args):
    path, threshold = args
    try:
        df = pd.read_parquet(path)
        total_frames = len(df)
        if total_frames == 0:
            return None
            
        # Check for missing hips
        # Pose is a list of dicts.
        # We need indices 23 (Left Hip) and 24 (Right Hip).
        # If the list is too short, or if the dicts are missing, it's a fail.
        
        missing_count = 0
        for pose in df['pose']:
            # MediaPipe Pose usually returns 33 landmarks or empty list.
            if len(pose) < 25: # Need at least up to index 24
                missing_count += 1
                continue
                
            # Check if coordinates are effectively zero (sometimes MP returns 0,0,0 for missing)
            # But usually it's just missing from the list or the list is empty.
            # Let's check visibility if present, or just existence.
            # Assuming existence in list is enough for now, but let's check for 0,0,0 just in case.
            
            l_hip = pose[23]
            r_hip = pose[24]
            
            if l_hip.get('x', 0) == 0 and l_hip.get('y', 0) == 0:
                missing_count += 1
                continue
                
            if r_hip.get('x', 0) == 0 and r_hip.get('y', 0) == 0:
                missing_count += 1
                continue
                
        missing_pct = (missing_count / total_frames) * 100
        
        if missing_pct > threshold:
            return (path.name, missing_pct, total_frames)
            
        return None
        
    except Exception as e:
        print(f"Error reading {path}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Directory containing raw keypoints parquet files")
    parser.add_argument("--threshold", type=float, default=10.0, help="Report videos with > X% missing hips")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker processes")
    args = parser.parse_args()
    
    files = list(Path(args.dir).rglob("*.parquet"))
    print(f"Scanning {len(files)} videos for missing hips (Threshold: {args.threshold}%)...")
    
    tasks = [(p, args.threshold) for p in files]
    
    bad_videos = []
    
    with multiprocessing.Pool(args.workers) as pool:
        for result in tqdm(pool.imap_unordered(check_video, tasks), total=len(tasks)):
            if result:
                bad_videos.append(result)
                
    print("\n" + "="*60)
    print(f"MISSING HIPS REPORT (> {args.threshold}%)")
    print("="*60)
    print(f"{'Video Name':<40} | {'Missing %':<10} | {'Frames':<10}")
    print("-" * 60)
    
    bad_videos.sort(key=lambda x: x[1], reverse=True)
    
    for name, pct, frames in bad_videos:
        print(f"{name:<40} | {pct:<10.2f}% | {frames:<10}")
        
    print("="*60)
    print(f"Total flagged videos: {len(bad_videos)} / {len(files)}")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
