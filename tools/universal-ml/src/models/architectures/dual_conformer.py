import torch
import torch.nn as nn
from .conformer import ConformerBlock

class DualConformerModel(nn.Module):
    """
    Dual-Stream Conformer Architecture for ASL Translation.
    
    Splits input into Hands and Body streams, processes them with independent 
    Conformer encoders, fuses them, and processes with a main Conformer encoder.
    
    Streams:
    - Hands: Indices 44-85 (42 landmarks) -> Fine-grained detail
    - Body: Indices 0-43 (44 landmarks) -> Global context (Pose + Face)
    """
    def __init__(self, 
                 num_classes, 
                 input_dim=602, # Not used directly, calculated from splits
                 hidden_dim=256, 
                 num_layers=2, # Layers for Main Encoder
                 nhead=4, 
                 dropout=0.1, 
                 kernel_size=17,
                 acc_layers=2, # Accessory/Stream Layers
                 **kwargs):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # --- Stream Configs ---
        # Derive channels from input_dim (assuming 86 landmarks)
        if input_dim % 86 != 0:
            raise ValueError(f"DualConformer Error: Input dim {input_dim} is not divisible by 86 landmarks. Geometry features (804 dim) are not supported by this architecture yet. Please use TCN, LSTM, or standard Conformer.")
        
        self.num_channels = input_dim // 86
        
        # Hands: 42 landmarks * C channels
        self.hand_input_dim = 42 * self.num_channels
        self.hand_hidden_dim = 128
        
        # Body: 44 landmarks * C channels
        self.body_input_dim = 44 * self.num_channels
        self.body_hidden_dim = 128
        
        # --- Stream 1: Hands Encoder ---
        self.hand_proj = nn.Sequential(
            nn.Linear(self.hand_input_dim, self.hand_hidden_dim),
            nn.LayerNorm(self.hand_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        # Layers for Stream
        self.hand_encoder = nn.ModuleList([
            ConformerBlock(self.hand_hidden_dim, nhead=2, kernel_size=kernel_size, dropout=dropout)
            for _ in range(acc_layers)
        ])
        
        # --- Stream 2: Body Encoder ---
        self.body_proj = nn.Sequential(
            nn.Linear(self.body_input_dim, self.body_hidden_dim),
            nn.LayerNorm(self.body_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        # Layers for Stream
        self.body_encoder = nn.ModuleList([
            ConformerBlock(self.body_hidden_dim, nhead=2, kernel_size=kernel_size, dropout=dropout)
            for _ in range(acc_layers)
        ])
        
        # --- Fusion ---
        # Concatenate (128 + 128 = 256)
        self.fusion_proj = nn.Sequential(
            nn.Linear(self.hand_hidden_dim + self.body_hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # --- Main Encoder ---
        # Uses standard params (e.g., 256 dim, 4 heads)
        self.main_encoder = nn.ModuleList([
            ConformerBlock(hidden_dim, nhead=nhead, kernel_size=kernel_size, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        print(f"🏗️ Initialized DualConformerModel (Dynamic Channels: {self.num_channels})")
        print(f"   - Hands: {self.hand_input_dim}->{self.hand_hidden_dim} (2 Layers)")
        print(f"   - Body:  {self.body_input_dim}->{self.body_hidden_dim} (2 Layers)")
        print(f"   - Main:  {hidden_dim} (Fused) -> {hidden_dim} ({num_layers} Layers)")

    def forward(self, x, lengths=None):
        # x: (B, T, 86, C) OR (B, T, input_dim)
        
        B, T = x.shape[:2]
        
        # Ensure (B, T, 86, C)
        if x.dim() == 3:
            # Check if matching config input_dim
             x = x.view(B, T, 86, self.num_channels)

        # --- 1. Split Streams ---
        # Body: 0-43 (44 nodes)
        x_body = x[:, :, :44, :]
        # Hands: 44-86 (42 nodes)
        x_hands = x[:, :, 44:, :]
        
        # Flatten for Linear Projection
        x_body = x_body.reshape(B, T, -1)   # (B, T, 44*C)
        x_hands = x_hands.reshape(B, T, -1) # (B, T, 42*C)
        
        # --- 2. Create Mask ---
        # Shared mask for all encoders since they preserve time T
        mask = None
        if lengths is not None:
             # mask[b, t] = True if padding
            mask = torch.arange(T, device=x.device).expand(B, T) >= lengths.unsqueeze(1)
            
        # --- 3. Run Stream Encoders ---
        
        # Body Stream
        h_body = self.body_proj(x_body)
        for layer in self.body_encoder:
            h_body = layer(h_body, mask)
            
        # Hands Stream
        h_hands = self.hand_proj(x_hands)
        for layer in self.hand_encoder:
            h_hands = layer(h_hands, mask)
            
        # --- 4. Fusion ---
        # Concatenate along feature dimension
        h_fused = torch.cat([h_body, h_hands], dim=-1) # (B, T, 256)
        h_fused = self.fusion_proj(h_fused)
        
        # --- 5. Main Encoder ---
        for layer in self.main_encoder:
            h_fused = layer(h_fused, mask)
            
        # Return features (B, T, 256)
        return h_fused
