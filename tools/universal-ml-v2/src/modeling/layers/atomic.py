import torch.nn as nn
from src.core.registry import register

@register("linear")
class LinearAdapter(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias=bias)

@register("relu")
class ReLUAdapter(nn.ReLU):
    def __init__(self, inplace=False):
        super().__init__(inplace=inplace)

@register("dropout")
class DropoutAdapter(nn.Dropout):
    def __init__(self, p=0.5, inplace=False):
        super().__init__(p=p, inplace=inplace)

@register("flatten")
class FlattenAdapter(nn.Flatten):
    def __init__(self, start_dim=1, end_dim=-1):
        super().__init__(start_dim=start_dim, end_dim=end_dim)

@register("max_pool1d")
class MaxPool1dAdapter(nn.MaxPool1d):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__(kernel_size, stride=stride, padding=padding)

@register("embedding")
class EmbeddingAdapter(nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)

@register("conv2d")
class Conv2dAdapter(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

from typing import Union, List
@register("slice")
class SliceAdapter(nn.Module):
    """
    Slices the input tensor along the last dimension.
    """
    def __init__(self, start_idx: int = 0, end_idx: int = -1, indices: List[int] = None):
        super().__init__()
        self.start = start_idx
        self.end = end_idx
        self.indices = indices
        
    def forward(self, x):
        # Assumes slicing last dimension
        if self.indices is not None:
             # Discontinuous slicing
             return x[..., self.indices]
             
        if self.end == -1:
            return x[..., self.start:]
        return x[..., self.start:self.end]

@register("conv1d")
class Conv1dAdapter(nn.Conv1d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

@register("conv_transpose1d")
class ConvTranspose1dAdapter(nn.ConvTranspose1d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

@register("upsample")
class UpsampleAdapter(nn.Module):
    def __init__(self, scale_factor=2.0, mode='nearest'):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode=mode)
        
    def forward(self, x):
        # x: (N, C, T) usually for 1D upsampling
        return self.upsample(x)
