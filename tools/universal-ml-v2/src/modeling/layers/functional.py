import torch
import torch.nn as nn
from src.core.registry import register

@register("permute")
class Permute(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims
        
    def forward(self, x):
        return x.permute(*self.dims)

@register("view")
class View(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape
        
    def forward(self, x):
        # Handle -1 or explicit shapes
        # If shape has -1, use standard view.
        # But if we need to infer B, T dynamically, standard view is limited if we pass explicit ints?
        # Typically x.view(x.size(0), -1) etc.
        # If user passes -1, it works.
        return x.reshape(*self.shape) # Reshape is safer for contiguous issues

@register("flatten")
class Flatten(nn.Module):
    def __init__(self, start_dim=1, end_dim=-1):
        super().__init__()
        self.flatten = nn.Flatten(start_dim, end_dim)
        
    def forward(self, x):
        return self.flatten(x)

@register("unflatten")
class Unflatten(nn.Module):
    def __init__(self, dim, unflattened_size):
        super().__init__()
        # Unflattened size should be tuple/list
        self.unflatten = nn.Unflatten(dim, unflattened_size)
    
    def forward(self, x):
        return self.unflatten(x)
