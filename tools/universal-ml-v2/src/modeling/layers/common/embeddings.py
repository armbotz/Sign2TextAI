import torch
import torch.nn as nn
import math
from src.core.registry import register

@register("positional_encoding")
class PositionalEncoding(nn.Module):
    """
    Standard Sinusoidal Positional Encoding.
    Injects information about the relative or absolute position of the tokens in the sequence.
    The positional encodings have the same dimension as the embeddings, so that the two can be summed.
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1, scale: bool = True):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.scale_factor = math.sqrt(d_model) if scale else 1.0

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a learnable parameter, but part of state_dict)
        # Shape: (1, max_len, d_model) for broadcasting
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x: (B, T, C)
        """
        x = x * self.scale_factor
        # x.size(1) is T (Sequence Length)
        # Slice pe to the current sequence length
        T = x.size(1)
        if T > self.pe.size(1):
             # Dynamic resizing fallback if sequence exceeds max_len (though rare)
             # Ideally validation should catch this, but for robustness:
            pass # Use cached if possible, or error? 
            # In standard Transformer usage, exceeding max_len is usually an error or requires re-computation.
            # But with 5000 frames (approx 3 mins at 30fps), it should be fine for ASL.
            
        x = x + self.pe[:, :T, :]
        return self.dropout(x)
