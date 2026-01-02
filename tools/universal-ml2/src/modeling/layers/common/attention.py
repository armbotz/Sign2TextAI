import torch
import torch.nn as nn
import math

class RelPosEnc(nn.Module):
    """
    Relative Positional Encoding (Transformer-XL style / Conformer Style).
    Adds positional info to the input.
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x: (Batch, Time, Dim)
        """
        length = x.size(1)
        return x + self.pe[:length, :].unsqueeze(0)

class MultiHeadSelfAttention(nn.Module):
    """
    Standard MHSA.
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"
        
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x, mask=None):
        """
        x: (Batch, Time, Dim)
        mask: (Batch, Time) or (Batch, 1, Time, Time)
        """
        B, T, D = x.shape
        
        # (B, T, H, head_dim) -> (B, H, T, head_dim)
        q = self.query(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores: (B, H, T, T)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        
        if mask is not None:
             # Apply mask (assume mask is 0 for pad, 1 for keep -> fill huge neg)
             # Or boolean mask
             scores = scores.masked_fill(mask == 0, -1e9)
             
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Context: (B, H, T, head_dim)
        context = torch.matmul(attn, v)
        
        # Combine heads: (B, T, D)
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        
        return self.out(context)
