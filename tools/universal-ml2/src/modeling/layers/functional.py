# functional.py
import torch
import torch.nn as nn
from typing import Tuple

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
        return x.reshape(*self.shape)
