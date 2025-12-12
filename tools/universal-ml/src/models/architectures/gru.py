import torch
import torch.nn as nn

class GRUModel(nn.Module):
    def __init__(self, num_classes, input_dim=1629, hidden_dim=256, num_layers=3, dropout=0.1, **kwargs):
        super().__init__()
        if kwargs:
            raise TypeError(f"GRUModel received unexpected arguments: {list(kwargs.keys())}")
        
        self.lstm = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, lengths=None):
        # x: (Batch, Time, Feats)
        
        # Pack sequence if lengths are provided
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            
        out, _ = self.lstm(x)
        
        if lengths is not None:
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
            
        return self.fc(out)
