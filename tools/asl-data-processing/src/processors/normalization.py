import numpy as np
from typing import Dict, Any
from ..core.processor import BaseProcessor

class NormalizationProcessor(BaseProcessor):
    """
    Normalizes landmark coordinates with Rotation Correction.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.method = config.get('method', 'rotation_agnostic')
        
        # Indices in the REDUCED set (92 landmarks)
        # Assumes SelectionProcessor has run
        self.l_shoulder_idx = 0
        self.r_shoulder_idx = 1
        self.l_hip_idx = 6
        self.r_hip_idx = 7

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalizes keypoints.
        Input: data['keypoints'] (T, N, 4) -> (x, y, z, c)
        Output: data['coords_2d'] (T, N, 2) or (T, N, 3) if 3D reserved
        """
        if 'keypoints' not in data:
            return data
            
        keypoints = data['keypoints']
        T, N, C = keypoints.shape
        
        # Split Coords and Confidence
        coords_3d = keypoints[:, :, :3]
        confidence = keypoints[:, :, 3]
        
        # 0. Minimal 3D Normalization (User Request)
        if self.method == 'simple_3d':
            # Center on Neck, Keep Z, No Rotation/Scale
            l_shoulder = coords_3d[:, self.l_shoulder_idx, :]
            r_shoulder = coords_3d[:, self.r_shoulder_idx, :]
            
            neck = (l_shoulder + r_shoulder) / 2.0
            centered = coords_3d - neck[:, np.newaxis, :]
            
            data['coords_2d'] = centered.astype(np.float32) # Actually 3D
            data['confidence'] = confidence.astype(np.float32)
            return data
        
        # 1. Center on Neck
        l_shoulder = coords_3d[:, self.l_shoulder_idx, :]
        r_shoulder = coords_3d[:, self.r_shoulder_idx, :]
        l_hip = coords_3d[:, self.l_hip_idx, :]
        r_hip = coords_3d[:, self.r_hip_idx, :]
        
        neck = (l_shoulder + r_shoulder) / 2.0
        centered = coords_3d - neck[:, np.newaxis, :]
        
        # 2. Rotate
        apply_rotation = (self.method == 'rotation_agnostic')
        
        if apply_rotation:
            mid_hip = (l_hip + r_hip) / 2.0
            v = mid_hip - neck
            vx = v[:, 0]
            vy = v[:, 1]
            
            angles = np.arctan2(vy, vx)
            target_angle = np.pi / 2.0
            rotation_angle = target_angle - angles
            
            c = np.cos(rotation_angle)
            s = np.sin(rotation_angle)
            
            R = np.zeros((T, 2, 2))
            R[:, 0, 0] = c
            R[:, 0, 1] = -s
            R[:, 1, 0] = s
            R[:, 1, 1] = c
            
            xy = centered[:, :, :2]
            rotated_xy = np.einsum('tij,tnj->tni', R, xy)
        else:
            rotated_xy = centered[:, :, :2]
            
        # 3. Scale based on shoulder distance (as per PRD)
        shoulder_vec = l_shoulder - r_shoulder
        shoulder_widths = np.linalg.norm(shoulder_vec[:, :2], axis=1)
        
        if len(shoulder_widths) > 0:
            scale_ref = np.percentile(shoulder_widths, 90)
        else:
            scale_ref = 1.0
            
        if scale_ref < 1e-6:
            scale_ref = 1.0
            
        normalized = rotated_xy / scale_ref
        
        data['coords_2d'] = normalized.astype(np.float32)
        data['confidence'] = confidence.astype(np.float32)
        
        return data
