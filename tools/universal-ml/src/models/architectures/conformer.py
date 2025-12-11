import torch
import torch.nn as nn
import math

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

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
        self.sa = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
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
        # x: (Time, Batch, Dim)
        
        # FF1 (Macaron style: 0.5 * FF)
        x = x + 0.5 * self.ff1(x)
        
        # Self Attention
        x_norm = self.norm_sa(x)
        attn_out, _ = self.sa(x_norm, x_norm, x_norm, key_padding_mask=mask)
        x = x + self.dropout_sa(attn_out)
        
        # Convolution
        # Conv expects (Batch, Dim, Time)
        x_conv = x.permute(1, 2, 0)
        x_conv = self.norm_conv(x_conv.permute(0, 2, 1)).permute(0, 2, 1) # LayerNorm on (B, T, D)
        x_conv = self.conv(x_conv)
        x = x + x_conv.permute(2, 0, 1)
        
        # FF2
        x = x + 0.5 * self.ff2(x)
        
        return self.norm_out(x)

class ConformerModel(nn.Module):
    def __init__(self, num_classes, input_dim=1629, hidden_dim=256, num_layers=4, nhead=4, dropout=0.1, kernel_size=15):
        super().__init__()
        
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.layers = nn.ModuleList([
            ConformerBlock(hidden_dim, nhead, kernel_size=kernel_size, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths=None):
        # x: (Batch, Time, Feats) -> (Time, Batch, Feats)
        x = x.permute(1, 0, 2)
        x = self.embedding(x)
        
        # Mask
        mask = None
        if lengths is not None:
            # lengths is likely on CPU or GPU, we need to ensure compatibility
             # (Time, Batch, Feats) -> x.size(0) is Time, x.size(1) is Batch
            time_steps, batch_size, _ = x.size()
            
            # Create mask (Batch, Time)
            # mask[b, t] = True if t >= length[b] (Padding)
            mask = torch.arange(time_steps, device=x.device).expand(batch_size, time_steps) >= lengths.unsqueeze(1)
            
        for layer in self.layers:
            x = layer(x, mask)
            
        # (Time, Batch, Feats) -> (Batch, Time, Feats)
        x = x.permute(1, 0, 2)
        
        return self.fc(x)
