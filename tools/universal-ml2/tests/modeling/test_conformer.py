import pytest
import torch
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.modeling.layers.blocks.conformer import ConformerBlock

def test_conformer_block():
    """Test Conformer Block output shape."""
    # Input: (Batch, Time, Dim)
    # usually Conformer expects channel last? Or sequence? 
    # Standard transformers: B, T, D.
    x = torch.randn(2, 50, 64)
    
    block = ConformerBlock(d_model=64, num_heads=4, conv_kernel_size=3)
    
    out = block(x)
    assert out.shape == (2, 50, 64)
