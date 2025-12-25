import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class TransformerModel(nn.Module):
    def __init__(self, num_classes, input_dim=1629, hidden_dim=256, num_layers=4, nhead=4, dropout=0.1, **kwargs):
        super().__init__()
        if kwargs:
            raise TypeError(f"TransformerModel received unexpected arguments: {list(kwargs.keys())}")
        
        self.hidden_dim = hidden_dim
        
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout=dropout)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=nhead, 
            dim_feedforward=hidden_dim*4, 
            dropout=dropout
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths=None):
        # x: (Batch, Time, Feats) -> (Time, Batch, Feats) for Transformer
        x = x.permute(1, 0, 2)
        
        x = self.embedding(x) * math.sqrt(self.hidden_dim)
        x = self.pos_encoder(x)
        
        # Create padding mask if lengths are provided
        # src_key_padding_mask: (Batch, Time) - True where padded
        mask = None
        if lengths is not None:
            batch_size, max_len = x.size(1), x.size(0)
            mask = torch.arange(max_len, device=x.device).expand(batch_size, max_len) >= lengths.unsqueeze(1)
        
        output = self.transformer_encoder(x, src_key_padding_mask=mask)
        
        # output: (Time, Batch, Hidden) -> (Batch, Time, Hidden)
        output = output.permute(1, 0, 2)
        
        return self.fc(output)
