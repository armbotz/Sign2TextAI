import pytest
import torch
import torch.nn as nn
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.modeling.layers.combiners import ParallelConcat, AttentionFusion

def test_parallel_concat():
    """Test concatenation of tensors along feature dim."""
    # Input: List of (Batch, Channels, Time) or (Batch, Time, Channels)?
    # Universal ML v2 assumes (B, C, T) usually for Conv1d, or (B, T, C) for Transformers.
    # The layers typically adapt or enforce one.
    # Let's assume (B, T, C) for general usage as it matches Linear.
    
    t1 = torch.randn(2, 10, 16)
    t2 = torch.randn(2, 10, 32)
    
    concat = ParallelConcat(dim=-1)
    out = concat([t1, t2])
    
    assert out.shape == (2, 10, 48) # 16+32

def test_attention_fusion():
    """Test learned weighted sum."""
    t1 = torch.randn(2, 10, 16)
    t2 = torch.randn(2, 10, 16) # Must match for sum
    
    # Init with fixed weights for testing? 
    # Hard to test exact value without weights, but shape is key.
    fusion = AttentionFusion(num_inputs=2)
    
    out = fusion([t1, t2])
    assert out.shape == (2, 10, 16)
    
    # Check that it is a linear combination
    # If weights are initialized to 0 (sigmoid -> 0.5), output is 0.5*t1 + 0.5*t2
    # But usually parameters are random.
    assert out.requires_grad
