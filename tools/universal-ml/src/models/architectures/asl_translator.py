import torch
import torch.nn as nn
import math
from .shift_gcn import ShiftGCN, get_adjacency_matrix, get_dual_adjacency_matrices
from .squeezeformer import SqueezeFormerBlock
from .transformer import PositionalEncoding

class ASLTranslator(nn.Module):
    """
    ASL Translator V2
    - Input: (B, T, 86, 7)
    - Encoder: ShiftGCN (Spatial) + SqueezeFormer (Temporal)
    - Mode: Multi-Encoder (Dual Stream) supported.
    """
    def __init__(self, 
                 num_classes, 
                 input_dim=602, 
                 hidden_dim=256, 
                 num_layers=4, 
                 dropout=0.1,
                 mode='pretrain', 
                 multi_encoder=False,
                 output_format='default', # 'default' or 'features'
                 **kwargs):
        super().__init__()
        if kwargs:
            # raise TypeError(f"ASLTranslator received unexpected arguments: {list(kwargs.keys())}")
            # Relax check for now
            pass
            
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.multi_encoder = multi_encoder
        self.output_format = output_format
        self.num_nodes = 86
        
        if self.multi_encoder:
            # --- DUAL ENCODER (Hands + Body) ---
            print("🏗️ Initializing Dual-Encoder Architecture (Hands + Body)")
            
            # Derive channels from input_dim
            if input_dim % 86 != 0:
                raise ValueError(f"Input dim {input_dim} is not divisible by 86 landmarks.")
            self.num_channels = input_dim // 86
            print(f"   - Dynamic Channels: {self.num_channels}")
            
            # Get split matrices
            # A_body (44x44), A_hands (42x42)
            A_body, A_hands = get_dual_adjacency_matrices()
            
            SUB_DIM = 128
            SUB_LAYERS = 2 # Reduced depth per encoder
            
            # --- Stream 1: Body (0-43, 44 nodes) ---
            self.proj_body = nn.Linear(self.num_channels, SUB_DIM)
            self.gcn_body = nn.ModuleList([ShiftGCN(SUB_DIM, SUB_DIM, A_body) for _ in range(2)])
            
            # PE for Body Stream
            self.pos_encoder_body = PositionalEncoding(SUB_DIM, max_len=5005, dropout=dropout)
            
            self.temporal_body = nn.ModuleList([
                SqueezeFormerBlock(SUB_DIM, SUB_DIM, dropout=dropout) for _ in range(SUB_LAYERS)
            ])
            
            # --- Stream 2: Hands (44-85, 42 nodes) ---
            self.proj_hands = nn.Linear(self.num_channels, SUB_DIM)
            self.gcn_hands = nn.ModuleList([ShiftGCN(SUB_DIM, SUB_DIM, A_hands) for _ in range(2)])
            
            # PE for Hands Stream
            self.pos_encoder_hands = PositionalEncoding(SUB_DIM, max_len=5005, dropout=dropout)
            
            self.temporal_hands = nn.ModuleList([
                SqueezeFormerBlock(SUB_DIM, SUB_DIM, dropout=dropout) for _ in range(SUB_LAYERS)
            ])
            
            # --- Fusion ---
            # Concat (128+128=256) -> MLP -> 256
            self.fusion_mlp = nn.Sequential(
                nn.Linear(SUB_DIM * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            
        else:
            # --- SINGLE ENCODER (Original) ---
            self.num_channels = input_dim // self.num_nodes
            
            # 1. Embedding
            self.embedding = nn.Linear(self.num_channels, hidden_dim)
            
            # 2. Spatial Encoder (Shift-GCN)
            self.adj = get_adjacency_matrix()
            self.gcn_layers = nn.ModuleList([
                ShiftGCN(hidden_dim, hidden_dim, self.adj)
                for _ in range(2) 
            ])
            
            # PE for Single Stream
            self.pos_encoder = PositionalEncoding(hidden_dim, max_len=5005, dropout=dropout)
            
            # 3. Temporal Encoder (SqueezeFormer)
            self.temporal_layers = nn.ModuleList([
                SqueezeFormerBlock(hidden_dim, hidden_dim, dropout=dropout)
                for _ in range(num_layers)
            ])
        
        # --- Heads ---
        if self.mode == 'pretrain':
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim, input_dim),
                # nn.Sigmoid() 
            )
        else:
            self.classifier = nn.Linear(hidden_dim, num_classes)
            
    def forward(self, x, lengths=None, return_features=None):
        # x: (B, T, input_dim) or (B, T, 86, 7)
        # We need to handle both reshape logic
        B, T = x.shape[:2]

        # Determine if we return features
        # If arg is passed, use it. Else use self.output_format
        if return_features is None:
            return_features = (self.output_format == 'features')
        
        if self.multi_encoder:
            # --- DUAL FORWARD ---
            
            # Reshape to (B, T, 86, 7)
            if x.dim() == 3:
                x = x.view(B, T, 86, 7)
            
            # Split
            x_body = x[:, :, :44, :]
            x_hands = x[:, :, 44:, :]
            
            # --- Stream 1: Body ---
            # Project: (B, T, 44, 7) -> (B, T, 44, 128)
            h_body = self.proj_body(x_body) 
            # Permute to (B, C, T, V)
            h_body = h_body.permute(0, 3, 1, 2)
            
            for gcn in self.gcn_body:
                h_body = gcn(h_body) # Output matches Input (B, C, T, V)
            
            # Spatial Pool: Mean over V (dim 3) -> (B, C, T)
            h_body = torch.mean(h_body, dim=3)
            # Permute to (B, T, C) for SqueezeFormer
            h_body = h_body.permute(0, 2, 1)
            
            # Add PE + Scale (SUB_DIM=128)
            h_body = h_body * math.sqrt(128.0)
            h_body = self.pos_encoder_body(h_body)
            
            # Masking
            mask = None
            if lengths is not None:
                 mask = torch.arange(T, device=x.device).expand(B, T) >= lengths.unsqueeze(1)
            
            for layer in self.temporal_body:
                h_body = layer(h_body, key_padding_mask=mask)
                
            # --- Stream 2: Hands ---
            # Project
            h_hands = self.proj_hands(x_hands)
            # Permute to (B, C, T, V)
            h_hands = h_hands.permute(0, 3, 1, 2)
            
            for gcn in self.gcn_hands:
                h_hands = gcn(h_hands)
                
            # Spatial Pool
            h_hands = torch.mean(h_hands, dim=3)
            # Permute back
            h_hands = h_hands.permute(0, 2, 1)
            
            # Add PE + Scale
            h_hands = h_hands * math.sqrt(128.0)
            h_hands = self.pos_encoder_hands(h_hands)
            
            for layer in self.temporal_hands:
                h_hands = layer(h_hands, key_padding_mask=mask)
                
            # --- Fusion ---
            h_fused = torch.cat([h_body, h_hands], dim=-1) # (B, T, 256)
            x = self.fusion_mlp(h_fused) # (B, T, 256)
            
        else:
            # --- SINGLE FORWARD ---
            if x.dim() == 3:
               x = x.view(B, T, self.num_nodes, self.num_channels)
            
            x = self.embedding(x) # (B, T, 86, H)
            
            # Convert to (B, C, T, V)
            x = x.permute(0, 3, 1, 2)
            
            for gcn in self.gcn_layers:
                x = gcn(x) 
            
            # Spatial Pooling (V is dim 3)
            x = torch.mean(x, dim=3) # (B, C, T)
            
            # Permute back to (B, T, C)
            x = x.permute(0, 2, 1)
            
            # Add PE + Scale
            x = x * math.sqrt(self.hidden_dim)
            x = self.pos_encoder(x)
            
            mask = None
            if lengths is not None:
                mask = torch.arange(T, device=x.device).expand(B, T) >= lengths.unsqueeze(1)
            
            for layer in self.temporal_layers:
                x = layer(x, key_padding_mask=mask)
                
        # --- Output Logic ---
        if return_features:
            return x
            
        if self.mode == 'pretrain':
            return self.decoder(x)
        else:
            return self.classifier(x)
