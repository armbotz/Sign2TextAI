import numpy as np
from typing import List

class Normalizer:
    """
    Normalizes landmark coordinates.
    1. Center: Subtract Neck position (Midpoint of Shoulders).
    2. Scale: Divide by Shoulder Width.
    3. Drop Z-axis.
    """
    def __init__(self):
        # Indices in the REDUCED set
        # Because FeatureSelector adds Pose First (and we removed sort()):
        # Index 0 = MediaPipe 11 (Left Shoulder)
        # Index 1 = MediaPipe 12 (Right Shoulder)
        self.l_shoulder_idx = 0
        self.r_shoulder_idx = 1

    def process(self, keypoints: List[float], num_frames: int, num_landmarks: int) -> List[float]:
        """
        Normalizes the keypoints.
        """
        # Reshape (Frames, Landmarks, 3)
        kps = np.array(keypoints).reshape(num_frames, num_landmarks, 3)
        
        # 1. Center on Neck (Midpoint of Shoulders)
        l_shoulder = kps[:, self.l_shoulder_idx:self.l_shoulder_idx+1, :]
        r_shoulder = kps[:, self.r_shoulder_idx:self.r_shoulder_idx+1, :]
        
        neck = (l_shoulder + r_shoulder) / 2.0
        
        # If Shoulders are 0,0,0 (missing), neck is 0,0,0.
        # Imputation should handle this, but if not, subtracting 0 is fine.
        kps = kps - neck
        
        # 2. Scale by Shoulder Width
        # Calculate Euclidean distance
        width = np.linalg.norm(l_shoulder - r_shoulder, axis=2) # (Frames, 1)
        
        # Avoid division by zero
        width[width == 0] = 1.0
        
        # Reshape width for broadcasting: (Frames, 1, 1)
        width = width[:, :, np.newaxis]
        
        kps = kps / width
        
        # 3. Drop Z-axis (Reduce to 2D)
        kps = kps[:, :, :2]
        
        return kps.flatten().tolist()
