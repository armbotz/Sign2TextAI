import torch
import torch.nn as nn
from .shift_gcn import ShiftGCN, get_adjacency_matrix
from .squeezeformer import SqueezeFormerBlock

class ASLTranslator(nn.Module):
    """
    ASL Translator V2
    - Input: (B, T, 86, 7)
    - Encoder: ShiftGCN (Spatial) + SqueezeFormer (Temporal)
    - Pre-train Head: Decoder (Reconstruction)
    - Fine-tune Head: Linear (Text)
    """
    def __init__(self, 
                 num_classes, 
                 input_dim=602, # Not used directly, we use (86, 7)
                 hidden_dim=256, 
                 num_layers=4, 
                 dropout=0.1,
                 mode='pretrain', **kwargs): # 'pretrain' or 'finetune'
        super().__init__()
        if kwargs:
            raise TypeError(f"ASLTranslator received unexpected arguments: {list(kwargs.keys())}")
        self.mode = mode
        self.hidden_dim = hidden_dim
        
        self.input_dim = input_dim
        self.num_nodes = 86
        self.num_channels = input_dim // self.num_nodes
        
        # --- 1. Input Embedding ---
        # Input: (B, T, 86, C)
        # We project the C channels to hidden_dim, keeping 86 nodes.
        # Output: (B, T, 86, hidden_dim)
        self.embedding = nn.Linear(self.num_channels, hidden_dim)
        
        # --- 2. Spatial Encoder (Shift-GCN) ---
        self.adj = get_adjacency_matrix()
        self.gcn_layers = nn.ModuleList([
            ShiftGCN(hidden_dim, hidden_dim, self.adj)
            for _ in range(2) # 2 layers of GCN
        ])
        
        # --- 3. Temporal Encoder (SqueezeFormer) ---
        # Input to SqueezeFormer needs to be (B, T, C_total)
        # We flatten (86, hidden_dim) -> (86 * hidden_dim) ?
        # OR we pool the nodes?
        # Usually we pool nodes (Global Average Pooling) to get a single vector per frame.
        # (B, T, 86, H) -> Mean(dim=2) -> (B, T, H)
        self.temporal_layers = nn.ModuleList([
            SqueezeFormerBlock(hidden_dim, hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        # --- 4. Heads ---
        if self.mode == 'pretrain':
            # Decoder: Reconstruct (B, T, 86, C)
            # (B, T, H) -> (B, T, input_dim)
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim, input_dim),
                nn.Sigmoid() # Assuming normalized data in [-1, 1] or [0, 1]? 
                             # Data is normalized but not strictly bounded. 
                             # Sigmoid might limit range too much if data is [-1.7, 1.7].
                             # Remove activation or use Tanh?
                             # Let's use Linear (no activation) for regression.
            )
        else:
            # Classification Head
            self.classifier = nn.Linear(hidden_dim, num_classes)
            
    def forward(self, x, lengths=None):
        # x: (B, T, input_dim) -> Reshape to (B, T, 86, C)
        B, T, _ = x.size()
        x = x.view(B, T, self.num_nodes, self.num_channels)
        
        # 1. Embedding
        x = self.embedding(x) # (B, T, 86, H)
        
        # 2. Spatial GCN
        # GCN expects (N, T, V, C)
        for gcn in self.gcn_layers:
            x = gcn(x) # (B, T, 86, H)
            
        # 3. Spatial Pooling
        # Aggregate 86 nodes into 1 feature vector per frame
        x = torch.mean(x, dim=2) # (B, T, H)
        
        # Create Padding Mask
        # lengths: (B,)
        # mask: (B, T) where True = Padding (Ignored)
        if lengths is not None:
            # Create boolean mask: True where idx >= length
            # Ensure lengths is on same device
            batch_size, max_len = x.shape[:2]
            mask = torch.arange(max_len, device=x.device).expand(batch_size, max_len) >= lengths.unsqueeze(1)
        else:
            mask = None
        
        # 4. Temporal Encoder
        for layer in self.temporal_layers:
            x = layer(x, key_padding_mask=mask) # (B, T, H)
            
        # 5. Head
        if self.mode == 'pretrain':
            out = self.decoder(x) # (B, T, 602)
            # Reshape back to (B, T, 86, 7) if needed, but loss expects flat usually
            # Let's return flat 602
            return out
        else:
            out = self.classifier(x) # (B, T, num_classes)
            return out
