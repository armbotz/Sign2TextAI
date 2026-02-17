import pytest
import torch
from src.core.registry import get as get_from_registry
import src.model.layers.blocks # Ensure registered

def test_instantiate_via_registry():
    """
    Use Registry.get('STGCNBlock') to create instance.
    Expect: Success.
    """
    block_cls = get_from_registry("layers", "STGCNBlock")
    block = block_cls({"in_dim": 3, "out_dim": 16})
    assert isinstance(block, torch.nn.Module)

def test_shape_check_stgcn():
    """
    Pass input (B, T, V, C).
    Expect: Output shape preserves B and T.
    """
    block_cls = get_from_registry("layers", "STGCNBlock")
    block = block_cls({"in_dim": 3, "out_dim": 16})
    
    # Batch size 2, 10 frames, 86 nodes, 3 channels
    x = torch.randn(2, 10, 86, 3)
    out = block(x)
    
    assert out.shape == (2, 10, 86, 16)
