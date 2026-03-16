import torch
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from typing import List

class BatchVisualizer:
    """
    Visualizes a batch of sign language data (features) as a video grid.
    Useful for verifying augmentations and data loading.
    """
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Connections
        self.mp_holistic = mp.solutions.holistic
        self.POSE_CONN = list(self.mp_holistic.POSE_CONNECTIONS)
        self.HAND_CONN = list(self.mp_holistic.HAND_CONNECTIONS)
        # Face is too dense, maybe skip connections or use contours?
        self.FACE_CONN = list(self.mp_holistic.FACEMESH_CONTOURS)

    def draw_skeleton(self, img: np.ndarray, landmarks: np.ndarray):
        """
        landmarks: (V, 3) -- assumed x, y, z.
        """
        h, w, _ = img.shape
        
        # Landmarks are normalized 0-1 usually.
        # But after rotation/scaling logic, they might be centered around 0?
        # If raw MP data: x,y in [0,1].
        # RandomRotate center? 
        # Geometric aug usually keeps them in roughly same scale if centered.
        # Let's assume input needs scaling to pixel coords.
        
        points = []
        for i in range(landmarks.shape[0]):
            x, y, z = landmarks[i]
            # Simple projection: Ignore Z
            px = int(x * w)
            py = int(y * h)
            points.append((px, py))
            cv2.circle(img, (px, py), 2, (0, 0, 255), -1)
            
        # Draw Connections (indices must match FLATTENED order)
        # We need to map MP indices to our flattened indices.
        # This is hard because we don't know exactly which indices match what without a map.
        # If we downloaded 86 points via `asl.py`, we know the blocks:
        # 0-32: Pose (33)
        # 33-500: Face (468) -> Validation Logic?
        # Wait, our runtime adapter outputs 258 feats -> 86 points?
        # Or full 543?
        # asl.py `process` method subsets to `SELECTED_INDICES` (86).
        # So we CANNOT use standard MP connection lists directly because indices are shifted!
        
        # For verification, just drawing dots is often enough to see "Human Shape".
        # Drawing connections requires re-mapping indices.
        pass

    def visualize_lossless(self, batch, filename="batch_viz.mp4"):
        """
        batch: Dict from DataLoader
        """
        features = batch['features'] # (N, T, D)
        lengths = batch['feature_lengths']
        
        N = min(features.shape[0], 4)
        H, W = 400, 400
        
        # Grid dimensions
        grid_rows = 2
        grid_cols = 2
        full_h = grid_rows * H
        full_w = grid_cols * W
        
        fps = 30
        out_path = str(self.output_dir / filename)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_path, fourcc, fps, (full_w, full_h))
        
        max_T = lengths[:N].max().item()
        
        for t in range(int(max_T)):
            canvas = np.zeros((full_h, full_w, 3), dtype=np.uint8) + 255 # White background
            
            for i in range(N):
                if t >= lengths[i]: continue
                
                # Get coords
                flat = features[i, t].numpy()
                lm = flat.reshape(-1, 3) 
                
                # Draw
                r, c = i // 2, i % 2
                
                # Sub-canvas extraction (not view, copy?)
                # Easier to compute offsets
                off_x = c * W
                off_y = r * H
                
                # Draw dots relative to offset
                for pt_idx in range(lm.shape[0]):
                    x, y, _ = lm[pt_idx]
                    # Check range. If augmented, might be <0 or >1.
                    # Clip for visualization
                    px = int(x * W) + off_x
                    py = int(y * H) + off_y
                    
                    if 0 <= px < full_w and 0 <= py < full_h:
                        color = (255, 0, 0) # Blue
                        # Color code by body part? 
                        # 0-32 Pose (Red), 33-78 Face (Blue)??
                        # Since we subset, hard to say. 
                        # Pose usually first 8-ish points in our subset?
                        cv2.circle(canvas, (px, py), 2, color, -1)
                        
            out.write(canvas)
            
        out.release()
        print(f"Saved batch visualization to {out_path}")
