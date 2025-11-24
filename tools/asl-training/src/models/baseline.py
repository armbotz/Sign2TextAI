import torch
import torch.nn as nn

class ASLModel(nn.Module):
    def __init__(self, num_classes: int, input_dim: int = 1629, hidden_dim: int = 256, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        
        # 1. Projection Layer
        # Reduces the high-dimensional input (1629) to something manageable
        self.layer_norm = nn.LayerNorm(input_dim)
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 2. Bi-LSTM Encoder
        # Captures temporal context
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 3. Classification Head
        # Projects to character classes
        # Input: hidden_dim * 2 (because bidirectional)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        
    def forward(self, x: torch.Tensor, lengths: torch.Tensor = None) -> torch.Tensor:
        """
        x: (Batch, Time, Features)
        lengths: (Batch,) - Valid lengths of each sequence
        """
        # Project
        x = self.layer_norm(x)
        x = self.projection(x)
        
        # Pack sequence for LSTM (handles variable lengths efficiently)
        if lengths is not None:
            # Enforce CPU for lengths as required by pack_padded_sequence
            x_packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out_packed, _ = self.lstm(x_packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        else:
            out, _ = self.lstm(x)
            
        # Classify
        logits = self.fc(out)
        
        # Output: (Batch, Time, NumClasses)
        # Note: CTCLoss expects (Time, Batch, NumClasses) usually, 
        # but we can permute in the training loop or here.
        # Let's return (Batch, Time, NumClasses) and permute in loss calculation for clarity.
        return logits
