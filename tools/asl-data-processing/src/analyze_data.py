import argparse
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path
from tqdm import tqdm
import glob

def analyze_shards(data_dir: Path):
    shards = sorted(list(data_dir.glob("*.parquet")))
    if not shards:
        print(f"No parquet files found in {data_dir}")
        return

    total_frames = 0
    missing_pose_frames = 0
    missing_nose_frames = 0 # If pose exists but nose is 0,0,0
    
    print(f"Analyzing {len(shards)} shards in {data_dir}...")
    
    for shard in tqdm(shards):
        try:
            table = pq.read_table(shard, columns=['mask', 'keypoints', 'length'])
            
            # mask is a list of int8. In the schema it's a list.
            # We need to flatten it or iterate.
            # mask column: List<int8> [Pose, Face, Left, Right] per sample?
            # Wait, process_sentence returns 'mask': all_masks (flat list for the whole segment)
            # No, process_sentence:
            # all_masks.extend(frame_mask) -> So it's T * 4 integers.
            # The schema says: 'mask', pa.list_(pa.int8())
            # So for one row (one video segment), 'mask' is a list of length T*4.
            
            masks = table['mask'].to_pylist() # List of Lists
            kps = table['keypoints'].to_pylist() # List of Lists
            
            for i, vid_mask in enumerate(masks):
                # vid_mask is [P, F, L, R, P, F, L, R, ...]
                # Reshape to (T, 4)
                num_frames = len(vid_mask) // 4
                
                # Check Pose Mask (Index 0, 4, 8...)
                pose_masks = vid_mask[0::4]
                missing_pose = pose_masks.count(0)
                missing_pose_frames += missing_pose
                total_frames += num_frames
                
                # Check Nose Coordinates if Pose is present
                # Nose is the first 3 values of the Pose section.
                # Pose is the first 33*3 = 99 values of the keypoints for each frame.
                # Structure of kps: [Pose(99), Face(468*3), Left(21*3), Right(21*3)] repeated T times.
                # Stride = 1629
                
                vid_kps = kps[i]
                stride = 1629
                
                for f in range(num_frames):
                    if pose_masks[f] == 1:
                        # Check Nose (first 3 floats)
                        base_idx = f * stride
                        nose_x = vid_kps[base_idx]
                        nose_y = vid_kps[base_idx + 1]
                        nose_z = vid_kps[base_idx + 2]
                        
                        if nose_x == 0.0 and nose_y == 0.0 and nose_z == 0.0:
                            missing_nose_frames += 1

        except Exception as e:
            print(f"Error reading {shard}: {e}")

    print("\n" + "="*30)
    print("ANALYSIS REPORT")
    print("="*30)
    print(f"Total Frames Scanned: {total_frames:,}")
    print(f"Missing Pose Frames:  {missing_pose_frames:,} ({missing_pose_frames/total_frames*100:.2f}%)")
    print(f"Missing Nose Frames:  {missing_nose_frames:,} (Pose present but Nose=0)")
    print("="*30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="data/processed_data", help="Directory containing parquet shards")
    args = parser.parse_args()
    
    analyze_shards(Path(args.dir))
