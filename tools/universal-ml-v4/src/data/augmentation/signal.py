import torch
import torch.nn as nn
from typing import Dict, Any
from src.core.registry import register

@register("augmentation", "SignalAugmentation")
class SignalAugmentation(nn.Module):
    """
    Applies signal-level noise and masking to keypoints.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.noise_std = config.get("noise_std", 0.0)
        self.mask_prob = config.get("mask_prob", 0.0)

    def forward(self, keypoints: torch.Tensor) -> torch.Tensor:
        """
        Add Gaussian noise. Randomly set some frames/joints to zero (Masking).
        Input: (..., V, C) - works with any number of leading dimensions.
        """
        if self.noise_std <= 0 and self.mask_prob <= 0:
            return keypoints

        keypoints = keypoints.clone()

        if self.noise_std > 0:
            noise = torch.randn_like(keypoints) * self.noise_std
            channels_to_noise = min(keypoints.shape[-1], 3)
            keypoints[..., :channels_to_noise] += noise[..., :channels_to_noise]
            
        if self.mask_prob > 0:
            # Masking joints or frames. 
            # mask.shape will match all but the last dimension of keypoints.
            mask = torch.rand(keypoints.shape[:-1], device=keypoints.device) > self.mask_prob
            keypoints *= mask.unsqueeze(-1)
            
        return keypoints
