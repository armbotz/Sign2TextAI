import torch
import torch.nn as nn
import math
from src.core.registry import register

@register("positional_encoding")
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter)
        self.register_buffer('pe', pe.unsqueeze(0)) # (1, max_len, d_model)

    def forward(self, x):
        """
        x: (B, T, D)
        """
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]

@register("temporal_positional_encoding")
class TemporalPositionalEncoding(nn.Module):
    """
    PE for ST-GCN style inputs (N, C, V, T).
    Adds PE along the Time axis to the Channel dimension.
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # Standard PE generation
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Shape: (max_len, d_model) -> (1, d_model, 1, max_len) for broadcasting
        self.register_buffer('pe', pe.transpose(0, 1).unsqueeze(0).unsqueeze(2)) 

    def forward(self, x):
        """
        x: (N, C, V, T)
        """
        T = x.size(3)
        return x + self.pe[:, :, :, :T]

@register("stgcn_embedding")
class STGCNEmbedding(nn.Module):
    """
    Projects Input (N, T, V, C) -> (N, Hidden, V, T).
    Used as Stem for ST-GCN.
    """
    def __init__(self, in_channels=None, hidden_dim=64, activation='relu', input_dim=None):
        super().__init__()
        # Handle builder (input_dim) vs explicit (in_channels) aliases
        dim = in_channels if in_channels is not None else input_dim
        if dim is None:
            raise ValueError("STGCNEmbedding requires 'in_channels' or 'input_dim'")
            
        self.conv = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.act = nn.ReLU() if activation == 'relu' else nn.Identity()
        
    def forward(self, x):
        # x: (N, T, V, C) or (N, T, D)
        if x.ndim == 3:
            # (N, T, D) -> (N, D, T) -> (N, D, 1, T)
            # Treat D as Channels, T as Time, V=1
            x = x.permute(0, 2, 1).unsqueeze(2)
        else:
            # (N, T, V, C) -> (N, C, V, T)
            x = x.permute(0, 3, 2, 1)
        
        x = self.conv(x)
        x = self.act(x)
        return x
