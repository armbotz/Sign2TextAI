"""
inspect_keypoints.py — Inspect keypoint parquet files for consistency.

Reports:
  - Total file count
  - Face landmark count consistency (468 vs 478)
  - Hand detection rate (left/right)
  - Frame count statistics (min, max, mean, median)
  - Schema verification

Usage:
    python scripts/data_analysis/inspect_keypoints.py --dir data/keypoints/how2sign/train --sample 30
    python scripts/data_analysis/inspect_keypoints.py --dir data/keypoints/asl_citizen/all --sample 100
"""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def inspect_keypoints(keypoints_dir: str, sample_size: int = 30, seed: int = 42) -> None:
    """Inspect keypoint parquet files in a directory."""
    kp_dir = Path(keypoints_dir)
    if not kp_dir.exists():
        print(f"[ERROR] Directory not found: {kp_dir}")
        sys.exit(1)

    files = sorted([f for f in kp_dir.iterdir() if f.suffix == ".parquet"])
    total_files = len(files)
    print(f"\n{'='*60}")
    print(f"  Keypoint Inspection: {kp_dir.name}")
    print(f"{'='*60}")
    print(f"  Directory: {kp_dir}")
    print(f"  Total parquet files: {total_files}")

    if total_files == 0:
        print("  [WARN] No parquet files found.")
        return

    # Sample
    random.seed(seed)
    sample_files = random.sample(files, min(sample_size, total_files))
    print(f"  Sampling: {len(sample_files)} files\n")

    face_counts = {}
    total_frames = 0
    lh_detected = 0
    rh_detected = 0
    pose_detected = 0
    face_detected = 0
    frame_lengths = []

    for f in sample_files:
        try:
            t = pq.read_table(str(f))
            n_rows = t.num_rows
            frame_lengths.append(n_rows)

            for i in range(n_rows):
                total_frames += 1

                # Face count
                face = t.column("face")[i].as_py()
                if face:
                    fc = len(face)
                    face_counts[fc] = face_counts.get(fc, 0) + 1
                    face_detected += 1

                # Hand detection
                lh = t.column("left_hand")[i].as_py()
                rh = t.column("right_hand")[i].as_py()
                if lh:
                    lh_detected += 1
                if rh:
                    rh_detected += 1

                # Pose detection
                pose = t.column("pose")[i].as_py()
                if pose:
                    pose_detected += 1

        except Exception as e:
            print(f"  [ERROR] {f.name}: {e}")

    # Report
    print(f"  --- Results ({len(sample_files)} files, {total_frames} frames) ---\n")

    print("  Face Landmark Counts:")
    for count, freq in sorted(face_counts.items()):
        pct = freq / max(face_detected, 1) * 100
        print(f"    {count} landmarks: {freq} frames ({pct:.1f}%)")

    print(f"\n  Detection Rates:")
    print(f"    Pose:       {pose_detected}/{total_frames} = {pose_detected/max(total_frames,1)*100:.1f}%")
    print(f"    Face:       {face_detected}/{total_frames} = {face_detected/max(total_frames,1)*100:.1f}%")
    print(f"    Left Hand:  {lh_detected}/{total_frames} = {lh_detected/max(total_frames,1)*100:.1f}%")
    print(f"    Right Hand: {rh_detected}/{total_frames} = {rh_detected/max(total_frames,1)*100:.1f}%")

    if frame_lengths:
        arr = np.array(frame_lengths)
        print(f"\n  Frame Count Stats (per video):")
        print(f"    Min: {arr.min()}, Max: {arr.max()}, Mean: {arr.mean():.1f}, Median: {np.median(arr):.1f}")

    # Schema from first file
    t0 = pq.read_table(str(sample_files[0]))
    print(f"\n  Schema:")
    for field in t0.schema:
        print(f"    {field.name}: {field.type}")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect keypoint parquet files")
    parser.add_argument("--dir", required=True, help="Path to keypoints directory")
    parser.add_argument("--sample", type=int, default=30, help="Number of files to sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    inspect_keypoints(args.dir, args.sample, args.seed)
