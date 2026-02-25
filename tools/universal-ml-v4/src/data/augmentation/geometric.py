import torch
import torch.nn as nn
import math
from typing import Dict, Any, Tuple, Union
from src.core.registry import register

@register("augmentation", "GeometricAugmentation")
class GeometricAugmentation(nn.Module):
    """
    Applies spatial transformations (Rotation, Scaling) to pose keypoints. 
    Supports vectorized batch processing.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.rotation_range = config.get("rotation_range", 0.0)  # in degrees
        
        scale_param = config.get("scale_range", 0.0)
        if isinstance(scale_param, (int, float)):
            self.scale_range = (1.0 - scale_param, 1.0 + scale_param)
        else:
            self.scale_range = tuple(scale_param)

    def forward(self, keypoints: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, T, V, C) or (T, V, C). 
        Apply random rotation matrix and scaling factor. 
        """
        if self.rotation_range <= 0 and self.scale_range == (1.0, 1.0):
            return keypoints

        # Clone to avoid in-place modification
        keypoints = keypoints.clone()
        
        device = keypoints.device
        
        # Determine shape and batch size
        orig_dim = keypoints.dim()
        if orig_dim == 3:
            # (T, V, C) -> (1, T, V, C)
            keypoints = keypoints.unsqueeze(0)
            B = 1
        elif orig_dim == 4:
            # (B, T, V, C)
            B = keypoints.shape[0]
        else:
            raise ValueError(f"Expected input of dimension 3 or 4, got {orig_dim}")
            
        # Current shape is (B, T, V, C)
        # C=3: [x, y, z]  or  C=7: [x, y, z, vx, vy, vz, confidence]
        C = keypoints.shape[-1]
        
        # 1. Apply scaling to position (x,y,z) and velocity (vx,vy,vz)
        if self.scale_range != (1.0, 1.0):
            scales = torch.empty(B, device=device).uniform_(*self.scale_range)
            s = scales.view(B, 1, 1, 1)
            # Scale position channels (0,1,2)
            keypoints[:, :, :, :3] *= s
            # Scale velocity channels (3,4,5) if present — velocity is in same units as position
            if C >= 6:
                keypoints[:, :, :, 3:6] *= s
            
        # 2. Apply rotation (Z-axis) to position (x,y) and velocity (vx,vy)
        if self.rotation_range > 0:
            angles = torch.empty(B, device=device).uniform_(-self.rotation_range, self.rotation_range)
            angles = angles * math.pi / 180.0
            
            cos_a = torch.cos(angles).view(B, 1, 1, 1)
            sin_a = torch.sin(angles).view(B, 1, 1, 1)
            
            # Rotate position (x, y)
            x = keypoints[:, :, :, 0:1].clone()
            y = keypoints[:, :, :, 1:2].clone()
            keypoints[:, :, :, 0:1] = x * cos_a - y * sin_a
            keypoints[:, :, :, 1:2] = x * sin_a + y * cos_a
            
            # Rotate velocity (vx, vy) with same angle — velocity is a vector
            if C >= 5:
                vx = keypoints[:, :, :, 3:4].clone()
                vy = keypoints[:, :, :, 4:5].clone()
                keypoints[:, :, :, 3:4] = vx * cos_a - vy * sin_a
                keypoints[:, :, :, 4:5] = vx * sin_a + vy * cos_a
            
        if orig_dim == 3:
            keypoints = keypoints.squeeze(0)
            
        return keypoints
