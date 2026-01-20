import torch
import torch.nn as nn
from src.modeling.layers.common.attention import RelativeMultiHeadAttention

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class FeedForward(nn.Module):
    def __init__(self, d_model, expansion_factor=4, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * expansion_factor),
            Swish(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion_factor, d_model),
            nn.Dropout(dropout),
        )
        
    def forward(self, x):
        return self.net(x)

class ConformerConvModule(nn.Module):
    """
    LN -> Pointwise -> GLU -> Depthwise -> BN -> Swish -> Pointwise -> Dropout
    """
    def __init__(self, d_model, kernel_size=31, dropout=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        # Pointwise 1
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        # Depthwise
        padding = (kernel_size - 1) // 2
        self.dw = nn.Conv1d(d_model, d_model, kernel_size, padding=padding, groups=d_model)
        self.bn = nn.BatchNorm1d(d_model)
        self.swish = Swish()
        # Pointwise 2
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x: (B, T, C)
        x = self.ln(x)
        x = x.transpose(1, 2) # (B, C, T)
        
        x = self.pw1(x)
        x = self.glu(x)
        x = self.dw(x)
        x = self.bn(x)
        x = self.swish(x)
        x = self.pw2(x)
        x = self.dropout(x)
        
        
        x = x.transpose(1, 2)
        return x

from src.core.registry import register

@register("conformer")
class ConformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, expansion_factor=4, kernel_size=31, dropout=0.1):
        super().__init__()
        self.ff1 = FeedForward(d_model, expansion_factor, dropout)
        self.attn = RelativeMultiHeadAttention(d_model, num_heads, dropout)
        self.conv = ConformerConvModule(d_model, kernel_size, dropout)
        self.ff2 = FeedForward(d_model, expansion_factor, dropout)
        self.ln = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout) 
        # Note: Dropout placement varies in implementations. We'll apply inside modules.
        
    def forward(self, x, mask=None):
        # FF1 (Macaron style: x = x + 0.5 * FF(x))
        x = x + 0.5 * self.ff1(x)
        
        # Attn
        # MHA expects (B, T, C)
        out = self.attn(x, x, x, key_padding_mask=mask)
        x = x + out
        
        # Conv
        x = x + self.conv(x)
        
        # FF2
        x = x + 0.5 * self.ff2(x)
        
        # Final LN
        x = self.ln(x)
        return x
