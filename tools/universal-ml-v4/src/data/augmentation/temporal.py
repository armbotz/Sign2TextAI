import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any
from src.core.registry import register

@register("augmentation", "TemporalScalingAugmentation")
class TemporalScalingAugmentation(nn.Module):
    """
    Applies temporal scaling (stretching or compressing) to pose keypoints
    by linearly interpolating the sequence length 'T'.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        scale_param = config.get("scale_range", 0.0)
        self.enabled = False
        
        if isinstance(scale_param, (int, float)) and scale_param > 0:
            self.scale_range = (1.0 - scale_param, 1.0 + scale_param)
            self.enabled = True
        elif isinstance(scale_param, (list, tuple)) and len(scale_param) == 2:
            self.scale_range = tuple(scale_param)
            if self.scale_range != (1.0, 1.0):
                self.enabled = True

    def forward(self, keypoints: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, T, V, C) or (T, V, C)
        Returns tensor resampled along the T dimension.
        """
        if not self.enabled:
            return keypoints

        orig_dim = keypoints.dim()
        if orig_dim == 3:
            # (T, V, C) -> (1, T, V, C)
            keypoints = keypoints.unsqueeze(0)
        elif orig_dim != 4:
            raise ValueError(f"Expected input of dimension 3 or 4, got {orig_dim}")

        B, T, V, C = keypoints.shape
        device = keypoints.device

        # Pick a random scaling factor for the whole batch (simpler)
        # OR random per sample. Interpolate requires all to be same size if batched.
        # Since this augmentation is often applied per-sample by standard dataset 
        # transforms (B=1 usually), or if B>1 we must interpolate everything together 
        # or we can't maintain a strict hyper-rectangular tensor shape!
        # Dataloaders process these BEFORE collation usually, so B=1. 
        # But if B>1, they all get scaled by the same factor so padding aligns.
        scale_factor = torch.empty(1).uniform_(*self.scale_range).item()
        
        T_new = max(1, int(T * scale_factor))
        
        if T_new == T:
            if orig_dim == 3:
                return keypoints.squeeze(0)
            return keypoints

        # Reshape to (B, V*C, T) for 1D interpolation
        # 1. Permute to (B, V, C, T)
        # 2. Reshape to (B, V*C, T)
        x = keypoints.permute(0, 2, 3, 1).contiguous()
        x = x.view(B, V * C, T)

        # Interpolate
        x_resampled = F.interpolate(x, size=T_new, mode='linear', align_corners=False)

        # Reshape back to (B, T_new, V, C)
        x_resampled = x_resampled.view(B, V, C, T_new)
        out = x_resampled.permute(0, 3, 1, 2).contiguous()

        if orig_dim == 3:
            out = out.squeeze(0)

        return out
