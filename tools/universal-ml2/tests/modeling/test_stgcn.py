import pytest
import torch
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.modeling.layers.blocks.stgcn import STGCNBlock

def test_stgcn_block():
    """Test STGCN Block output shape."""
    # Input: (Batch, InC, Vertices, Time)
    x = torch.randn(2, 64, 25, 50)
    # Adjacency: (K, V, V)
    A = torch.randn(3, 25, 25)
    
    # Init block
    # Stride 2 in time implies T/2 output?
    block = STGCNBlock(in_channels=64, out_channels=128, kernel_size=(3, 9), stride=2)
    
    out = block(x, A)
    
    # Time dim: 50 -> Stride 2 -> 25
    assert out.shape == (2, 128, 25, 25)
