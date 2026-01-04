import torch
import torch.nn as nn
import math
from src.core.registry import register

@register("rel_mha")
class RelativeMultiHeadAttention(nn.Module):
    """
    Multi-Head Attention with Relative Positional Encoding support (Simplified).
    For now, standard MHA wrapper to ensure interface compatibility.
    TODO: Implement full RelPos implementation from Transformer-XL/Conformer paper if needed.
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        
    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None):
        """
        query: (B, T, C)
        key_padding_mask: (B, T) True for padded positions (PyTorch convention: True=Ignore or False=Ignore?
            PyTorch MultiheadAttention:
            key_padding_mask: (N, S). If Bool, True indicates value should NOT be attended to.
        """
        # Note: PyTorch MHA returns (output, weights)
        out, _ = self.mha(query, key, value, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        return out
