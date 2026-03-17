import pytest
import torch
import torch.nn as nn
from src.model.builder import ModelBuilder

def test_build_linear_stack():
    """
    Config: Linear(10->auto) -> Linear(auto->5).
    """
    config = {
        "layers": [
            {"type": "LinearBlock", "in_dim": 10, "out_dim": 32},
            {"type": "LinearBlock", "in_dim": "auto", "out_dim": 5}
        ]
    }
    
    builder = ModelBuilder()
    model = builder.build_model(config, input_shape=(1, 10))
    
    assert len(model) == 2
    # Check dimensions
    assert model[0].net[0].in_features == 10
    assert model[0].net[0].out_features == 32
    assert model[1].net[0].in_features == 32
    assert model[1].net[0].out_features == 5
    
    # Test forward
    out = model(torch.randn(1, 10))
    assert out.shape == (1, 5)

def test_freeze_layers():
    """
    Config: freeze=['^0\\.'].
    """
    config = {
        "layers": [
            {"type": "LinearBlock", "in_dim": 10, "out_dim": 32},
            {"type": "LinearBlock", "in_dim": "auto", "out_dim": 5}
        ],
        "freeze": [r"^0\."] # Freeze first layer precisely
    }
    
    builder = ModelBuilder()
    model = builder.build_model(config, input_shape=(1, 10))
    
    # Parameters of model[0] (layer 0) should have requires_grad=False
    for name, p in model[0].named_parameters():
        assert p.requires_grad is False
        
    # Parameters of model[1] should have requires_grad=True
    for name, p in model[1].named_parameters():
        assert p.requires_grad is True

def test_auto_dim_4d():
    """
    Verify auto-dim works with (B, T, V, C) inputs.
    """
    config = {
        "layers": [
            {"type": "STGCNBlock", "in_dim": 3, "out_dim": 64},
            {"type": "LinearBlock", "in_dim": "auto", "out_dim": 128}
        ]
    }
    builder = ModelBuilder()
    # (Batch, Time, Nodes, Channels)
    model = builder.build_model(config, input_shape=(2, 10, 86, 3))
    
    assert model[1].net[0].in_features == 64
    
    out = model(torch.randn(2, 10, 86, 3))
    assert out.shape == (2, 10, 86, 128)
