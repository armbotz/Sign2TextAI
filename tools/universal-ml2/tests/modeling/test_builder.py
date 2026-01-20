import pytest
import torch
import torch.nn as nn
import os
import sys
from omegaconf import OmegaConf

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.core.registry import register
from src.modeling.builder import build_model

# Register a dummy layer to test builder
@register
class DummyLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.l = nn.Linear(input_dim, output_dim)
        
    def forward(self, x):
        return self.l(x)

def test_builder_dry_run():
    """Test auto input dimension resolution via dry run."""
    config = OmegaConf.create({
        "model": {
            "type": "graph",
            "layers": [
                # 1. Explicit
                {"name": "L1", "type": "DummyLayer", "params": {"input_dim": 10, "output_dim": 20}, "inputs": ["x"]},
                # 2. Auto Input Dim
                {"name": "L2", "type": "DummyLayer", "params": {"input_dim": "auto", "output_dim": 5}, "inputs": ["L1"]}
            ]
        }
    })
    
    # Input sample for dry run
    # (Batch, Dim)
    dummy_input = {"x": torch.randn(2, 10)}
    
    model = build_model(config, dummy_input)
    
    # Check L2 input dim
    # L1 output is 20. So L2 input should be 20.
    l2 = model.layers[1]
    assert l2.l.in_features == 20
    assert l2.l.out_features == 5

    # Run real forward
    out = model(dummy_input)
    assert out["L2"].shape == (2, 5)
