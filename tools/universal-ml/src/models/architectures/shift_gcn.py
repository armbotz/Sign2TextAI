import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ShiftGCN(nn.Module):
    """
    Shift-GCN: Spatial Graph Convolution with Zero-FLOP Shift Operation.
    
    Input: (N, T, V, C)
    Output: (N, T, V, C_out)
    """
    def __init__(self, in_channels, out_channels, adjacency_matrix):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Register Adjacency Matrix as a buffer (not a learnable parameter, but part of state)
        # Shape: (V, V)
        self.register_buffer('A', adjacency_matrix)
        
        # Pointwise Convolution (1x1 Conv)
        # We use Linear here because we can treat (N, T, V) as batch dimensions
        self.conv = nn.Linear(in_channels, out_channels)
        
        # BN and ReLU
        self.bn = nn.BatchNorm1d(out_channels * 86) # BN over features
        self.relu = nn.ReLU(inplace=True)
        
        # Initialize weights
        nn.init.kaiming_normal_(self.conv.weight)

    def forward(self, x):
        # x: (N, T, V, C)
        N, T, V, C = x.size()
        
        # 1. Shift Operation (Graph Shift)
        # We shift features to neighbors based on Adjacency Matrix A.
        # A is (V, V). x is (N*T, V, C).
        # We want output (N*T, V, C) where each node aggregates info from neighbors.
        # Standard GCN: A * X * W
        # Shift GCN variant: 
        # Here we implement a simplified GCN: A * X then Linear(W)
        
        x_reshaped = x.view(N * T, V, C)
        
        # Graph Convolution: A @ X
        # A: (V, V) -> 'uv' (u=target, v=source)
        # X: (N*T, V, C) -> 'bvc' (b=batch, v=node, c=channel)
        # Output: (N*T, V, C) -> 'buc'
        
        x_shifted = torch.einsum('uv, bvc -> buc', self.A, x_reshaped)
        
        # 2. Pointwise Conv (Linear)
        x_out = self.conv(x_shifted) # (N*T, V, C_out)
        
        # 3. BN + ReLU
        # BN expects (N, C, L) or (N, C).
        # We flatten V into C for BN? Or treat V as L?
        # Usually for GCNs, we treat (V, C) as features?
        # Let's flatten (N, T) into Batch, and (V, C) into Features?
        # Or (N, C, T, V)?
        # Let's stick to (N, C, T, V) standard for video GCNs usually.
        # But here we are (N, T, V, C).
        
        # Let's reshape for BN: (N, C_out, T, V) -> BN2d?
        # Or just BN1d on flattened features?
        # Let's do BN1d on (N*T, V*C_out) or similar.
        # Simpler: (N, C_out, T, V)
        x_out = x_out.view(N, T, V, self.out_channels)
        x_out = x_out.permute(0, 3, 1, 2) # (N, C, T, V)
        
        # Apply BN2d (treating T, V as spatial dims)
        # Actually, let's use BN2d
        if not hasattr(self, 'bn2d'):
             self.bn2d = nn.BatchNorm2d(self.out_channels).to(x.device)
             
        x_out = self.bn2d(x_out)
        x_out = self.relu(x_out)
        
        # Permute back to (N, T, V, C)
        x_out = x_out.permute(0, 2, 3, 1)
        
        return x_out

def get_adjacency_matrix():
    """
    Returns the static adjacency matrix (86x86) for ASL landmarks.
    Includes Standard MediaPipe connections + Bridge Connections.
    """
    num_nodes = 86
    adj = torch.eye(num_nodes) # Self-loops
    
    # --- 1. Define Node Mapping ---
    # 0-7: Pose (8)
    # 8-43: Face (36)
    # 44-64: Left Hand (21)
    # 65-85: Right Hand (21)
    
    # Helper to add bidirectional connection
    def connect(i, j):
        adj[i, j] = 1.0
        adj[j, i] = 1.0
        
    # --- 2. Pose Connections (Indices 0-7) ---
    # Map from original MediaPipe Pose indices to our 0-7 subset
    # Selected: [11, 12, 13, 14, 15, 16, 23, 24]
    # Local indices:
    # 0: 11 (L. Shoulder)
    # 1: 12 (R. Shoulder)
    # 2: 13 (L. Elbow)
    # 3: 14 (R. Elbow)
    # 4: 15 (L. Wrist)
    # 5: 16 (R. Wrist)
    # 6: 23 (L. Hip)
    # 7: 24 (R. Hip)
    
    # Shoulders
    connect(0, 1) # 11-12
    # Arms
    connect(0, 2) # 11-13
    connect(2, 4) # 13-15
    connect(1, 3) # 12-14
    connect(3, 5) # 14-16
    # Torso
    connect(0, 6) # 11-23
    connect(1, 7) # 12-24
    connect(6, 7) # 23-24
    
    # --- 3. Hand Connections (Indices 44-64 Left, 65-85 Right) ---
    # Standard 21-point hand topology
    # 0: Wrist
    # 1-4: Thumb
    # 5-8: Index
    # 9-12: Middle
    # 13-16: Ring
    # 17-20: Pinky
    
    def connect_hand(offset):
        # Wrist to fingers
        connect(offset+0, offset+1) # Thumb
        connect(offset+0, offset+5) # Index
        connect(offset+0, offset+9) # Middle
        connect(offset+0, offset+13) # Ring
        connect(offset+0, offset+17) # Pinky
        
        # Fingers
        for i in [1, 5, 9, 13, 17]:
            connect(offset+i, offset+i+1)
            connect(offset+i+1, offset+i+2)
            connect(offset+i+2, offset+i+3)
            
    connect_hand(44) # Left
    connect_hand(65) # Right
    
    # --- 4. Face Connections (Indices 8-43) ---
    # This is a subset of 36 points.
    # We can approximate connections or use the mesh.
    # For GCN, even a fully connected face or sparse connections work.
    # Let's connect them sequentially for now as a ring/grid, 
    # or just rely on the fact they are close.
    # Better: Connect spatially adjacent ones if we knew the topology of the 36 subset.
    # Assuming the subset preserves some structure (Brows, Eyes, Lips).
    # Let's add some basic connections within the face block to ensure flow.
    # Connect all Face points to a central point? Or just chain them?
    # Let's chain them 8-43 for now to ensure graph connectivity.
    for i in range(8, 43):
        connect(i, i+1)
    # Close the loop
    connect(43, 8)
    
    # --- 5. BRIDGE CONNECTIONS (CRITICAL) ---
    
    # Wrist Bridge
    # Left: Pose 4 (Wrist) <-> Left Hand 44 (Root)
    connect(4, 44)
    # Right: Pose 5 (Wrist) <-> Right Hand 65 (Root)
    connect(5, 65)
    
    # Neck Bridge
    # Face Anchor: Index 40 (Chin, based on user spec: 8 + 32 = 40)
    # Left Shoulder (0) <-> Chin (40)
    connect(0, 40)
    # Right Shoulder (1) <-> Chin (40)
    connect(1, 40)
    
    # Normalize Adjacency (D^-1/2 * A * D^-1/2)
    # Degree matrix
    D = torch.sum(adj, dim=1)
    D_inv_sqrt = torch.pow(D, -0.5)
    D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0.
    D_mat = torch.diag(D_inv_sqrt)
    
    # Normalized A
    adj_norm = torch.mm(torch.mm(D_mat, adj), D_mat)
    
    return adj_norm
