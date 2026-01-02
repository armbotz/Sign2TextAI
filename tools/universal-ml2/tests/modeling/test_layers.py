import pytest
import torch
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.modeling.layers.atomic import MLP
from src.modeling.layers.functional import Permute, View

def test_mlp():
    """Test Multi-Layer Perceptron shapes."""
    # (Batch, In)
    x = torch.randn(4, 16)
    mlp = MLP(in_dim=16, hidden_dims=[32, 64], dropout=0.0)
    out = mlp(x)
    assert out.shape == (4, 64)

def test_permute():
    """Test tensor permutation."""
    x = torch.randn(2, 3, 4) # B, C, T
    perm = Permute(dims=(0, 2, 1)) # -> B, T, C
    out = perm(x)
    assert out.shape == (2, 4, 3)

def test_view():
    """Test tensor reshaping."""
    x = torch.randn(2, 10, 4)
    view = View(shape=(-1, 40)) # Batch, Flatten
    out = view(x)
    assert out.shape == (2, 40)
