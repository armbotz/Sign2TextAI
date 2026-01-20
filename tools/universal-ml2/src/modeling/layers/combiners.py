import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

class ParallelConcat(nn.Module):
    """
    Concatenates a list of tensors along a specified dimension.
    Useful for merging branches (e.g., Hand + Body).
    """
    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        # inputs is a list of tensors
        return torch.cat(inputs, dim=self.dim)

class AttentionFusion(nn.Module):
    """
    Learns a scalar weight for each input and computes a weighted sum.
    Output = Sum(w_i * x_i)
    Useful for soft-selection between branches.
    """
    def __init__(self, num_inputs: int):
        super().__init__()
        # Learnable logits for weights
        self.weights_logits = nn.Parameter(torch.zeros(num_inputs))

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        """
        inputs: List of tensors of SAME shape.
        """
        if len(inputs) != len(self.weights_logits):
            raise ValueError(f"Expected {len(self.weights_logits)} inputs, got {len(inputs)}")

        # Softmax to ensure weights sum to 1
        weights = F.softmax(self.weights_logits, dim=0)
        
        output = 0
        for i, x in enumerate(inputs):
            output = output + x * weights[i]
            
        return output
