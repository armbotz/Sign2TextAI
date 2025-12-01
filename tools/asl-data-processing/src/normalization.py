import numpy as np
from typing import List, Tuple

class RotationNormalizer:
    """
    Normalizes landmark coordinates with Rotation Correction.
    1. Center: Subtract Neck (Midpoint of Shoulders).
    2. Rotate: Align shoulders horizontally.
    3. Scale: Divide by Shoulder Width.
    4. Drop Z: Return 2D coordinates.
    """
    def __init__(self):
        # Indices in the REDUCED set (92 landmarks)
        # FeatureSelector adds Pose First.
        # 0: Left Shoulder (11)
        # 1: Right Shoulder (12)
        # 6: Left Hip (23)
        # 7: Right Hip (24)
        self.l_shoulder_idx = 0
        self.r_shoulder_idx = 1
        self.l_hip_idx = 6
        self.r_hip_idx = 7

    def process(self, keypoints: np.ndarray, apply_rotation: bool = True) -> np.ndarray:
        """
        Args:
            keypoints: (T, 92, 3) array of x, y, z coordinates.
            apply_rotation: Whether to apply rotation correction.
            
        Returns:
            (T, 92, 2) array of normalized x, y coordinates.
        """
        T, N, D = keypoints.shape
        
        # 1. Center on Neck
        l_shoulder = keypoints[:, self.l_shoulder_idx, :] # (T, 3)
        r_shoulder = keypoints[:, self.r_shoulder_idx, :] # (T, 3)
        l_hip = keypoints[:, self.l_hip_idx, :] # (T, 3)
        r_hip = keypoints[:, self.r_hip_idx, :] # (T, 3)
        
        neck = (l_shoulder + r_shoulder) / 2.0 # (T, 3)
        
        # Broadcast subtraction
        centered = keypoints - neck[:, np.newaxis, :]
        
        # 2. Rotate (Align Torso Vertically)
        if apply_rotation:
            # Vector from Neck to Mid-Hip
            # We want this vector to point straight down (0, 1) or straight up (0, -1)?
            # In standard image coords (y down), Neck is (0,0), Mid-Hip is (0, +H).
            # So we want Neck->MidHip to be (0, +1).
            
            mid_hip = (l_hip + r_hip) / 2.0
            # Re-calculate centered mid_hip since we haven't rotated yet
            # mid_hip is (T, 3). neck is (T, 3).
            # Vector v = Mid-Hip - Neck
            v = mid_hip - neck # (T, 3)
            vx = v[:, 0]
            vy = v[:, 1]
            
            # Current angle relative to vertical (Positive Y-axis)
            # We want to rotate so that (vx, vy) becomes (0, +mag).
            # Angle of v relative to X-axis: atan2(vy, vx)
            # We want final angle to be 90 degrees (pi/2) -> (0, 1)
            # So we rotate by (pi/2 - angle).
            
            angles = np.arctan2(vy, vx) # (T,)
            target_angle = np.pi / 2.0 # 90 degrees (Down in image coords)
            rotation_angle = target_angle - angles
            
            c = np.cos(rotation_angle)
            s = np.sin(rotation_angle)
            
            # Rotation Matrix (T, 2, 2)
            # Standard rotation by theta:
            # [ c -s ]
            # [ s  c ]
            R = np.zeros((T, 2, 2))
            R[:, 0, 0] = c
            R[:, 0, 1] = -s
            R[:, 1, 0] = s
            R[:, 1, 1] = c
            
            # Apply rotation to X, Y
            xy = centered[:, :, :2] # (T, N, 2)
            rotated_xy = np.einsum('tij,tnj->tni', R, xy)
        else:
            # Skip rotation
            rotated_xy = centered[:, :, :2]
        
        # 3. Scale by Torso Height (90th Percentile)
        # Torso Height = Distance(Neck, Mid-Hip)
        # We can compute this from the original (or centered) coordinates.
        # Distance is invariant to rotation.
        
        mid_hip = (l_hip + r_hip) / 2.0
        
        # Vector from Mid-Hip to Neck (or vice versa)
        # Since we centered on Neck, Neck is at 0.
        # So distance is just norm(centered_mid_hip)
        # But let's use the raw points for clarity
        torso_vec = neck - mid_hip # (T, 3)
        
        # USE 2D DISTANCE (Ignore Z) as per "Torso Anchor" strategy
        # Z is unreliable. Vertical 2D height is stable under rotation.
        torso_heights = np.linalg.norm(torso_vec[:, :2], axis=1) # (T,)
        
        # Use 90th Percentile as the reference scale
        # This assumes the user is upright/closest at some point.
        # Robust against turning (foreshortening) and leaning.
        if len(torso_heights) > 0:
            scale_ref = np.percentile(torso_heights, 90)
        else:
            scale_ref = 1.0
            
        if scale_ref < 1e-6:
            scale_ref = 1.0
            
        # Broadcast division
        normalized = rotated_xy / scale_ref
        
        return normalized
