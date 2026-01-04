import torch
import torch.nn as nn
from src.modeling.layers.common.attention import RelativeMultiHeadAttention

def test_rel_attention_forward():
    """Verify Relative MHA shape (B, T, C) -> (B, T, C)."""
    d_model = 64
    num_heads = 4
    
    attn = RelativeMultiHeadAttention(d_model, num_heads)
    
    # Input (B, T, C) - Conformer usually operates on (B, T, C) or (B, C, T)??
    # PyTorch Transformer: (T, B, C) or (B, T, C) with batch_first=True.
    # We'll assume batch_first=True: (B, T, C).
    
    B, T, C = 2, 50, 64
    x = torch.randn(B, T, C)
    mask = torch.zeros(B, T).bool() # Padding mask
    
    out = attn(x, x, x, key_padding_mask=mask)
    
    assert out.shape == (B, T, C)
