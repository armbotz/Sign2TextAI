import json
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
import numpy as np
import argparse
from tqdm import tqdm
import os
import hashlib

class FastStitcher:
    def __init__(self, recipe_path, output_path, max_overlap=3, smooth_window=3):
        with open(recipe_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)["recipes"]
            
        self.output_path = output_path
        self.max_overlap = max_overlap
        self.smooth_window = smooth_window
        
        # Cache open Arrow readers by file path so we don't open them constantly
        self.readers = {}
        
        # We score overlap based on hand root/wrist alignment (indices 44=L_Wrist, 65=R_Wrist)
        # We also might include body elbows if available, but wrists jump the most in ASL.
        self.high_value_joints = [44, 65]
        
    def _get_table_reader(self, path):
         if path not in self.readers:
              print(f"Opening memory-mapped Arrow pool: {path}")
              self.readers[path] = ipc.open_file(path)
         return self.readers[path]

    def _get_clip_tensor(self, recipe_clip):
        reader = self._get_table_reader(recipe_clip["file_path"])
        idx = recipe_clip["row_index"]
        
        # Load table into memory once for O(1) random access slicing
        if not hasattr(self, 'tables'):
             self.tables = {}
        if recipe_clip["file_path"] not in self.tables:
             self.tables[recipe_clip["file_path"]] = reader.read_all()
             
        table = self.tables[recipe_clip["file_path"]]
        sliced = table.slice(idx, 1)
        
        # Extract features
        kp_flat = sliced.column("keypoints")[0].as_py()
        if isinstance(kp_flat, bytes):
             kp_flat = np.frombuffer(kp_flat, dtype=np.float32).copy()
             
        shape = sliced.column("shape")[0].as_py() # [T, V, C]
        
        # PyArrow large_lists sometimes come back as tuples or arrays, np.array handles it safely
        kp = torch.tensor(np.array(kp_flat), dtype=torch.float32).view(shape)
        # kp shape is (T, 86, 7). 
        # C=7: x,y,z,vx,vy,vz,conf.
        
        return kp

    def _score_overlap(self, tail_A, head_B, overlap_frames):
        """ Lower is better. Score mismatch on high value joints (x,y,z). """
        if overlap_frames == 0:
             return float('inf') # Prefer blending if possible
             
        # Extract the overlapping region
        region_A = tail_A[-overlap_frames:, self.high_value_joints, :3]
        region_B = head_B[:overlap_frames, self.high_value_joints, :3]
        
        # Mean absolute error over the overlapping frames and joints
        dist = torch.mean(torch.abs(region_A - region_B))
        return dist.item()

    def _blend_clips(self, A, B):
        """ Connects two (T, V, C) tensors using seam scoring and linear overlap. """
        max_k = min(self.max_overlap, A.size(0), B.size(0))
        
        if max_k == 0:
            return torch.cat([A, B], dim=0) # Zero length clip edge case
            
        best_k = 0
        best_score = float('inf')
        
        # Score candidates
        for k in range(1, max_k + 1):
             score = self._score_overlap(A, B, k)
             if score < best_score:
                  best_score = score
                  best_k = k
                  
        if best_k == 0 or best_score == float('inf'):
            # Fallback to pure concatenation
            return torch.cat([A, B], dim=0)
            
        # Perform Linear Interpolation blend over best_k frames
        blended_overlap = torch.zeros((best_k, A.size(1), A.size(2)), dtype=A.dtype)
        
        for i in range(best_k):
            alpha = (i + 1) / (best_k + 1)  # e.g. for k=1: alpha=0.5. For k=3: alphas=0.25, 0.5, 0.75
            
            frame_a = A[-(best_k - i)]
            frame_b = B[i]
            
            # Validity masks (joints that are not structurally zero)
            # Using absolute sum of spatial coordinates as proxy for existence
            valid_a = torch.abs(frame_a[:, :2]).sum(dim=1) > 1e-4
            valid_b = torch.abs(frame_b[:, :2]).sum(dim=1) > 1e-4
            
            # 1. Valid in both -> Interpolate linearly
            mask_both = valid_a & valid_b
            blended_overlap[i, mask_both] = frame_a[mask_both] * (1 - alpha) + frame_b[mask_both] * alpha
            
            # 2. Valid only in A -> Inherit from A
            mask_a_only = valid_a & (~valid_b)
            blended_overlap[i, mask_a_only] = frame_a[mask_a_only]
            
            # 3. Valid only in B -> Inherit from B
            mask_b_only = (~valid_a) & valid_b
            blended_overlap[i, mask_b_only] = frame_b[mask_b_only]
            
        # Re-calculate velocities for the blended frames (ch 3,4,5) to prevent jumps
        # simple difference of pos
        if A.size(2) >= 6:
            blended_overlap[:, :, 3:6] = 0.0 # Will be recalculated properly block-side, zero is safe
            
        # Combine: A's body + Blended Overlap + B's body
        T_a = A.size(0)
        T_b = B.size(0)
        
        stitched = torch.cat([
             A[:T_a - best_k], 
             blended_overlap, 
             B[best_k:]
        ], dim=0)
            
        return stitched
        
    def run(self):
         # Arrow schema
         schema = pa.schema([
            ("video_id", pa.string()),
            ("text", pa.string()),       # Target English text
            ("sentence", pa.string()),   # Gloss sequence joining
            ("keypoints", pa.large_binary()), # Raw bytes of the float32 array
            ("shape", pa.list_(pa.int32())),
            ("class_id", pa.int64()),    # -1 for seq2seq to indicate not a classification task
            ("split", pa.string())
         ])
         
         import os
         os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
         writer = ipc.RecordBatchFileWriter(self.output_path, schema)
         
         print(f"Stitching {len(self.manifest)} synthetic recipes...")
         
         batch_data = {
             "video_id": [], "text": [], "sentence": [], 
             "keypoints": [], "shape": [], "class_id": [], "split": []
         }
         batch_size = 500
         
         # Stats
         total_frames = 0
         
         for i, recipe in enumerate(tqdm(self.manifest)):
             # Assembly
             seq_tensor = None
             for clip_meta in recipe["clips"]:
                  clip = self._get_clip_tensor(clip_meta)
                  
                  if seq_tensor is None:
                      seq_tensor = clip
                  else:
                      seq_tensor = self._blend_clips(seq_tensor, clip)
                      
             # Validate integrity!
             if torch.isnan(seq_tensor).any() or torch.isinf(seq_tensor).any():
                  print(f"FAILED INTEGRITY: NaNs detected in stitched sample {i} '{recipe['english']}'")
                  continue
                  
             if seq_tensor.abs().max() > 1000:
                  print(f"FAILED INTEGRITY: Exploding coordinates detected in {i}")
                  continue
                  
             # Record
             flat_kps = np.array(seq_tensor.cpu().numpy(), dtype=np.float32).tobytes()
             hash_id = hashlib.md5(recipe["english"].encode()).hexdigest()[:16]
             gloss_seq = " ".join(recipe["surface_glosses"])
             
             batch_data["video_id"].append(f"synthetic_{hash_id}_{i}")
             batch_data["text"].append(recipe["english"])
             batch_data["sentence"].append(gloss_seq)
             batch_data["keypoints"].append(flat_kps)
             batch_data["shape"].append(list(seq_tensor.shape))
             batch_data["class_id"].append(-1)
             batch_data["split"].append("train")
             
             total_frames += seq_tensor.size(0)
             
             if len(batch_data["video_id"]) >= batch_size:
                 self._write_batch(writer, schema, batch_data)
                 batch_data = {k: [] for k in batch_data}
                 
         # Flush remaining
         if len(batch_data["video_id"]) > 0:
              self._write_batch(writer, schema, batch_data)
              
         writer.close()
         print(f"\nStitching Complete! Generated Arrow Shard: {self.output_path}")
         print(f"Average Sequence Length: {total_frames / len(self.manifest):.0f} frames")
         
    def _write_batch(self, writer, schema, batch_data):
        batch = pa.RecordBatch.from_arrays([
            pa.array(batch_data["video_id"]),
            pa.array(batch_data["text"]),
            pa.array(batch_data["sentence"]),
            pa.array(batch_data["keypoints"], type=schema.field("keypoints").type),
            pa.array(batch_data["shape"], type=schema.field("shape").type),
            pa.array(batch_data["class_id"]),
            pa.array(batch_data["split"])
        ], schema=schema)
        writer.write_batch(batch)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe-path", required=True)
    parser.add_argument("--output-path", required=True)
    
    args = parser.parse_args()
    
    stitcher = FastStitcher(args.recipe_path, args.output_path)
    stitcher.run()

if __name__ == "__main__":
    main()
