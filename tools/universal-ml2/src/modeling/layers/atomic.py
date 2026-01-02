import torch
import torch.nn as nn
from typing import List, Tuple

class MLP(nn.Module):
    """
    Simple Multi-Layer Perceptron with ReLU and Dropout.
    """
    def __init__(self, in_dim: int, hidden_dims: List[int], dropout: float = 0.0):
        super().__init__()
        layers = []
        curr_dim = in_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(curr_dim, h_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            curr_dim = h_dim
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# ----------------- Functional Wrappers for Sequential -----------------

class Permute(nn.Module):
    """
    Wrapper for torch.permute to use in nn.Sequential or Config.
    """
    def __init__(self, dims: Tuple[int, ...]):
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(*self.dims)

class View(nn.Module):
    """
    Wrapper for torch.view/reshape. 
    Use -1 for dynamic dims.
    """
    def __init__(self, shape: Tuple[int, ...]):
        super().__init__()
        self.shape = shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Resolve -1 logic vs Batch dimension handling?
        # PyTorch View handles -1 naturally.
        # But usually you want (Batch, -1). 
        # If shape is (-1, C), it just works.
        return x.reshape(*self.shape)
