import torch
import torch.nn as nn
import math
from typing import Dict, Any, Tuple, Union

class GeometricAugmentation(nn.Module):
    """
    Applies spatial transformations (Rotation, Scaling) to pose keypoints. 
    Supports vectorized batch processing.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.rotation_range = config.get("rotation_range", 0.0)  # in degrees
        
        # scale_range can be a single float 's' (range [1-s, 1+s]) 
        # or a tuple (min, max)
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
        is_batched = keypoints.dim() == 4
        if not is_batched:
            keypoints = keypoints.unsqueeze(0)
            
        B, T, V, C = keypoints.shape
        
        # 1. Apply scaling
        if self.scale_range != (1.0, 1.0):
            scales = torch.empty(B, device=device).uniform_(*self.scale_range)
            # Apply to coordinates (assume first 3 are x, y, z)
            channels_to_scale = min(C, 3)
            keypoints[:, :, :, :channels_to_scale] *= scales.view(B, 1, 1, 1)
            
        # 2. Apply rotation (Z-axis)
        if self.rotation_range > 0:
            angles = torch.empty(B, device=device).uniform_(-self.rotation_range, self.rotation_range)
            angles = angles * math.pi / 180.0
            
            cos_a = torch.cos(angles).view(B, 1, 1)
            sin_a = torch.sin(angles).view(B, 1, 1)
            
            x = keypoints[:, :, :, 0]
            y = keypoints[:, :, :, 1]
            
            new_x = x * cos_a - y * sin_a
            new_y = x * sin_a + y * cos_a
            
            keypoints[:, :, :, 0] = new_x
            keypoints[:, :, :, 1] = new_y
            
        if not is_batched:
            keypoints = keypoints.squeeze(0)
            
        return keypoints
