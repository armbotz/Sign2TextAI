import torch
import torch.nn as nn
from src.modeling.layers.blocks.conformer import ConformerBlock

def test_conformer_block_forward():
    """Verify Conformer Block (FF1 -> MHA -> Conv -> FF2 -> LN)."""
    d_model = 64
    num_heads = 4
    
    block = ConformerBlock(d_model, num_heads)
    
    # Input (B, T, C)
    B, T, C = 2, 50, 64
    x = torch.randn(B, T, C)
    
    out = block(x)
    
    assert out.shape == (B, T, C)
