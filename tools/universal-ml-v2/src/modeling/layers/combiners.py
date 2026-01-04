import torch
import torch.nn as nn
from src.core.registry import register

@register("parallel_concat")
class ParallelConcat(nn.Module):
    """
    Concatenates inputs from multiple branches along a dimension.
    """
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim
        
    def forward(self, *inputs):
        # inputs is a tuple of tensors
        return torch.cat(inputs, dim=self.dim)

@register("attention_fusion")
class AttentionFusion(nn.Module):
    """
    Weighted sum of inputs using learned scalars or tiny attention.
    Simplified: Learned scalar weights.
    """
    def __init__(self, num_branches):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(num_branches))
        self.softmax = nn.Softmax(dim=0)
        
    def forward(self, *inputs):
        # inputs: list of tensors of same shape
        w = self.softmax(self.weights)
        out = torch.zeros_like(inputs[0])
        for i, ten in enumerate(inputs):
            out = out + w[i] * ten
        return out
