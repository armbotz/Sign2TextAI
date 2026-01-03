import torch
import torch.nn as nn
from ..common.attention import MultiHeadSelfAttention

class TransformerBlock(nn.Module):
    """
    Standard Transformer Encoder Layer.
    """
    def __init__(self, d_model, num_heads, dropout=0.1, dim_feedforward=2048):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.activation = nn.ReLU()

    def forward(self, x, mask=None):
        """
        x: (B, T, D)
        mask: Optional mask for attention
        """
        # 1. Self Attention
        # Note: Pre-Norm vs Post-Norm. 
        # Standard implementation (Vaswani) is Post-Norm (Attn -> Add -> Norm)
        # GPT/Modern is often Pre-Norm (Norm -> Attn -> Add)
        # Let's stick to Post-Norm for now (Standard PyTorch behavior)
        
        src2 = self.self_attn(x, mask=mask)
        x = x + self.dropout(src2)
        x = self.norm1(x)
        
        # 2. Feed Forward
        src2 = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = x + self.dropout(src2)
        x = self.norm2(x)
        
        return x
