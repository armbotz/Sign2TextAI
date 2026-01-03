import torch
import torch.nn as nn
import torch.nn.functional as F
from ..common.attention import MultiHeadSelfAttention
from src.core.registry import register

class FeedForward(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        return self.net(x)

@register("conformer_block")
class ConformerBlock(nn.Module):
    """
    Simplified Conformer Block.
    FF1 -> MHSA -> Conv -> FF2 -> Norm
    """
    def __init__(self, d_model, num_heads, conv_kernel_size=31, dropout=0.1):
        super().__init__()
        self.ff1 = FeedForward(d_model, d_model*4, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        
        self.mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout, use_relative_pe=True)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Conv Module
        self.conv_norm = nn.LayerNorm(d_model)
        # Depthwise Conv1d
        # (B, T, D) -> (B, D, T)
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, conv_kernel_size, 
            padding=(conv_kernel_size-1)//2, 
            groups=d_model
        )
        self.pointwise_conv = nn.Conv1d(d_model, d_model, 1)
        
        self.ff2 = FeedForward(d_model, d_model*4, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, T, D)
        
        # 1. FF1 (Macaron style: usually 0.5 * FF(x))
        x = x + 0.5 * self.ff1(self.norm1(x))
        
        # 2. MHSA
        x = x + self.mhsa(self.norm2(x))
        
        # 3. Conv
        residual = x
        x_c = self.conv_norm(x)
        x_c = x_c.transpose(1, 2) # (B, D, T)
        x_c = self.depthwise_conv(x_c)
        x_c = F.silu(x_c)
        x_c = self.pointwise_conv(x_c)
        x = residual + x_c.transpose(1, 2)
        
        # 4. FF2
        x = x + 0.5 * self.ff2(self.norm3(x))
        
        return self.final_norm(x)
