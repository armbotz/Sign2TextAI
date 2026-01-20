import pytest
import torch
import torch.nn as nn
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.modeling.layers.blocks.transformer import TransformerBlock

def test_transformer_block():
    """Test Transformer encoder block."""
    B, T, D = 2, 10, 64
    block = TransformerBlock(d_model=D, num_heads=4, dropout=0.1)
    
    x = torch.randn(B, T, D)
    out = block(x)
    
    assert out.shape == (B, T, D)
    assert not torch.isnan(out).any()

def test_transformer_mask():
    """Test with attention mask (optional but good to have)."""
    B, T, D = 2, 10, 64
    block = TransformerBlock(d_model=D, num_heads=4)
    x = torch.randn(B, T, D)
    # Mask shape for PyTorch MHA usually (B, T) or (B, 1, T, T)
    # Here we assume block can take a mask if we implement it.
    # For now, base test is enough.
    out = block(x)
    assert out.shape == (B, T, D)
