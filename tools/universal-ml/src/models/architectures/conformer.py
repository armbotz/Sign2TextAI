import torch
import torch.nn as nn
import math

from .transformer import PositionalEncoding

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class Conv1dSubsampling(nn.Module):
    """
     Convolutional Subsampling to reduce sequence length (Stride 4).
     Essential for 24 FPS video to reduce time dim from ~500 -> ~125.
    """
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.conv = nn.Sequential(
            # Layer 1: Stride 2 (T -> T/2)
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Layer 2: Stride 2 (T/2 -> T/4)
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        # x: (Batch, Time, Dim) -> Permute for Conv1d -> (Batch, Dim, Time)
        x = x.permute(0, 2, 1) 
        x = self.conv(x)
        x = x.permute(0, 2, 1) # Back to (B, T/4, D)
        return self.out_proj(x)

class ConformerBlock(nn.Module):
    def __init__(self, d_model, nhead, kernel_size=31, dropout=0.1):
        super().__init__()
        
        # Feed Forward 1
        self.ff1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            Swish(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        
        # Self Attention
        self.norm_sa = nn.LayerNorm(d_model)
        self.sa = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dropout_sa = nn.Dropout(dropout)
        
        # Convolution
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, 1),
            nn.GLU(dim=1),
            nn.Conv1d(d_model, d_model, kernel_size, padding=(kernel_size - 1) // 2, groups=d_model), # Depthwise
            nn.BatchNorm1d(d_model),
            Swish(),
            nn.Conv1d(d_model, d_model, 1),
            nn.Dropout(dropout)
        )
        
        # Feed Forward 2
        self.ff2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            Swish(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # x: (Batch, Time, Dim)
        
        # FF1 (Macaron style: 0.5 * FF)
        x = x + 0.5 * self.ff1(x)
        
        # Self Attention
        x_norm = self.norm_sa(x)
        attn_out, _ = self.sa(x_norm, x_norm, x_norm, key_padding_mask=mask)
        x = x + self.dropout_sa(attn_out)
        
        # Convolution
        # Conv expects (Batch, Dim, Time)
        # x is (Batch, Time, Dim)
        x_conv = x.permute(0, 2, 1) # (B, D, T)
        x_conv = self.norm_conv(x_conv.permute(0, 2, 1)).permute(0, 2, 1) # LayerNorm on (B, T, D)
        x_conv = self.conv(x_conv)
        x = x + x_conv.permute(0, 2, 1) # Back to (B, T, D)
        
        # FF2
        x = x + 0.5 * self.ff2(x)
        
        return self.norm_out(x)

class ConformerModel(nn.Module):
    def __init__(self, num_classes, input_dim=1629, hidden_dim=256, num_layers=4, nhead=4, dropout=0.1, kernel_size=15):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # Fix 10: Temporal Subsampling (Stride 4)
        # Replaces simple Linear(1:1) with Conv1d(1:4)
        self.embedding = Conv1dSubsampling(input_dim, hidden_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        
        # Explicit Positional Encoding (Video Time)
        # Max length 5000 + 5 buffer for safety
        self.pos_encoder = PositionalEncoding(hidden_dim, max_len=5005, dropout=dropout)
        
        self.layers = nn.ModuleList([
            ConformerBlock(hidden_dim, nhead, kernel_size=kernel_size, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths=None):
        # x: (Batch, Time, Feats)
        x = self.embedding(x) 
        x = self.embedding_dropout(x)
        x = x * math.sqrt(self.hidden_dim) # Scaling
        
        x = self.pos_encoder(x) # Add "Video Time" signal
        
        # Mask
        mask = None
        if lengths is not None:
            # Fix 10: Adjust lengths for Subsampling (Stride 4)
            # Fix: Clamp to min=1 to prevent empty masks -> NaN Attention
            lengths = self.get_output_lengths(lengths)
             
            # (Batch, Time, Feats)
            batch_size, time_steps, _ = x.size()
            
            # Create mask (Batch, Time)
            # mask[b, t] = True if t >= length[b] (Padding)
            mask = torch.arange(time_steps, device=x.device).expand(batch_size, time_steps) >= lengths.unsqueeze(1)
            
        for layer in self.layers:
            x = layer(x, mask)
            
        return self.fc(x)

    def get_output_lengths(self, lengths):
        """
        Returns the output sequence lengths after subsampling.
        Used by CTC Loss and Decoder Masking.
        NOTE: Clamped to min=1 to prevent CTC/Attention NaNs on very short files.
        """
        # Fix: Clamp to min=1
        return torch.div(lengths, 4, rounding_mode='floor').clamp(min=1)
