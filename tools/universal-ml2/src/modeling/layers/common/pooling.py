import torch
import torch.nn as nn
from src.core.registry import register

@register("spatial_avg_pool")
class SpatialAvgPool(nn.Module):
    """
    Pools the spatial dimension (V) of (N, C, V, T) tensor.
    Returns (N, T, C).
    """
    def __init__(self):
        super().__init__()
        
    def forward(self, x):
        # x: (N, C, V, T)
        if x.ndim != 4:
            raise ValueError(f"SpatialAvgPool expects 4D input (N, C, V, T), got {x.shape}")
            
        # Mean over V (dim 2) -> (N, C, T)
        x = x.mean(dim=2)
        
        # Permute to (N, T, C) for Conformer/Transformer
        x = x.permute(0, 2, 1)
        
        return x
