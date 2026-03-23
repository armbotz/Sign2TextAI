import torch
import torch.nn as nn
import random
from typing import Dict, Any
from src.core.registry import register

@register("augmentation", "AdvancedMaskingAugmentation")
class AdvancedMaskingAugmentation(nn.Module):
    """
    Advanced dropout augmentation.
    1. Temporal Chunk Masking: Drops continuous blocks of frames.
    2. Spatial Limb Masking: Drops entire semantic body parts.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        # Temporal Config
        self.temporal_mask_prob = config.get("temporal_mask_prob", 0.0)
        self.temporal_max_ratio = config.get("temporal_max_ratio", 0.2)
        self.temporal_num_chunks = config.get("temporal_num_chunks", 1)
        
        # Spatial Config
        self.spatial_mask_prob = config.get("spatial_mask_prob", 0.0)
        
        # Limb Definitions (Mediapipe 86 format)
        # Using exact node subset indices defined by standard config mappings
        self.limbs = {
            "macro_body": list(range(0, 11)),
            "face": list(range(11, 44)),
            "left_hand": list(range(44, 65)),
            "right_hand": list(range(65, 86))
        }

    def forward(self, keypoints: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, T, V, C) or (T, V, C)
        """
        if self.temporal_mask_prob <= 0.0 and self.spatial_mask_prob <= 0.0:
            return keypoints

        is_3d = False
        if keypoints.dim() == 3:
            keypoints = keypoints.unsqueeze(0)
            is_3d = True
            
        B, T, V, C = keypoints.shape
        out = keypoints.clone()
        
        for b in range(B):
            # 1. Temporal Chunk Masking
            if self.temporal_mask_prob > 0 and random.random() < self.temporal_mask_prob:
                max_frames = int(T * self.temporal_max_ratio)
                if max_frames > 0:
                    frames_per_chunk = max(1, max_frames // self.temporal_num_chunks)
                    for _ in range(self.temporal_num_chunks):
                        if T - frames_per_chunk <= 0:
                            break
                        start_idx = random.randint(0, T - frames_per_chunk)
                        end_idx = start_idx + frames_per_chunk
                        out[b, start_idx:end_idx, :, :] = 0.0
                        
            # 2. Spatial Limb Masking
            if self.spatial_mask_prob > 0 and random.random() < self.spatial_mask_prob:
                # Pick exactly 1 limb dictionary chunk to drop
                target_limb_name = random.choice(list(self.limbs.keys()))
                target_nodes = self.limbs[target_limb_name]
                out[b, :, target_nodes, :] = 0.0
                
        if is_3d:
            out = out.squeeze(0)
            
        return out
