import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, num_classes: int, input_dim: int = 1629, hidden_dim: int = 256, num_layers: int = 3, dropout: float = 0.1, **kwargs):
        super().__init__()
        if kwargs:
            raise TypeError(f"LSTMModel received unexpected arguments: {list(kwargs.keys())}")
        self.layer_norm = nn.LayerNorm(input_dim)
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        
    def forward(self, x: torch.Tensor, lengths: torch.Tensor = None) -> torch.Tensor:
        x = self.layer_norm(x)
        x = self.projection(x)
        
        if lengths is not None:
            x_packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out_packed, _ = self.lstm(x_packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        else:
            out, _ = self.lstm(x)
            
        logits = self.fc(out)
        return logits
