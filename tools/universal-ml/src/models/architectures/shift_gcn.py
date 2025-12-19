import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ShiftGCN(nn.Module):
    """
    Shift-GCN: Spatial Graph Convolution (Optimized)
    
    Input: (N, C, T, V)  <-- CHANGED to Channel-First for efficiency
    Output: (N, C_out, T, V)
    """
    def __init__(self, in_channels, out_channels, adjacency_matrix):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Register Adjacency Matrix
        # A: (V, V)
        self.register_buffer('A', adjacency_matrix)
        
        # Pointwise Conv (1x1) equivalent to Linear
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        # BN and ReLU
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Init
        nn.init.kaiming_normal_(self.conv.weight)

    def forward(self, x):
        # x: (N, C, T, V)
        N, C, T, V = x.size()
        
        # 1. Graph Shift (Spatial Aggregation)
        # We want to multiply each (T, C) vector by A.
        # Efficiently: Reshape to (N*C*T, V) and matmul with A.
        # But wait, A is (V, V).
        # We want Output[v] = Sum(A[v, u] * Input[u])
        # If A is row-normalized (Sum rows = 1), then Output = A @ Input?
        # Let's check dims. Input is column vector? A @ x
        # PyTorch matmul: (..., V, V) @ (..., V, C)?
        # Here x is (N, C, T, V).
        # We want to mix V.
        # x @ A.T  => (..., V) @ (V, V) -> (..., V)
        # Element i of output = dot(x[...], A.T[:, i]) = dot(x[...], A[i, :])
        # = sum_j x[...j] * A[i, j]
        # This matches Output[i] = sum_j A[i, j] * Input[j]
        # So yes, x @ A.t() is correct.
        
        x = x.permute(0, 1, 2, 3).contiguous().view(N * C * T, V)
        x = torch.matmul(x, self.A.t()) # (N*C*T, V)
        x = x.view(N, C, T, V)
        
        # 2. Pointwise Conv (Mix Channels)
        # Conv2d on (N, C, T, V) works perfectly over T and V spatial dims
        x = self.conv(x)
        
        # 3. BN + ReLU
        x = self.bn(x)
        return self.relu(x)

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

def get_dual_adjacency_matrices():
    """
    Returns separate normalized adjacency matrices for Body (Pose+Face) and Hands.
    Returns: (A_body, A_hands)
    A_body: (44x44)
    A_hands: (42x42)
    """
    # 1. Get full Adjacency (Unnormalized for slicing)
    # We need the raw connectivity first, then normalize sub-graphs.
    # Refactoring slightly to reuse the connection definitions would be ideal,
    # but for safety/minimal change, we'll generate full and slice.
    
    # Actually, if we slice the Normalized matrix, rows won't sum correctly.
    # We must slice the raw (binary) matrix, then normalize.
    
    # Re-impl minimal raw generation to handle this cleanly without full refactor
    # or expose a 'raw' flag in get_adjacency_matrix.
    
    # Let's add a raw mode to get_adjacency_matrix
    return get_split_adjacency_matrices()

def get_split_adjacency_matrices():
    # Helper to build raw graph, slice, then normalize
    num_nodes = 86
    adj = torch.eye(num_nodes)
    
    # We copy-paste the connection logic briefly or refactor. 
    # Let's refactor slightly to avoid duplication if possible.
    # Actually, simply calling get_adjacency_matrix gives normalized.
    # We need raw.
    
    # ... (Re-implementing raw logic efficiently)
    # Pose: 0-7
    # Face: 8-43
    # Hands: 44-85
    
    # Note: connect(i, j) logic from above needs to be accessible.
    # Since we can't easily change the function signature above without breaking others,
    # let's just create a raw builder here.
    
    def connect(a, i, j):
        a[i, j] = 1.0
        a[j, i] = 1.0
        
    # --- POSE (0-7) ---
    connect(adj, 0, 1) # Shoulders
    connect(adj, 0, 2)
    connect(adj, 2, 4)
    connect(adj, 1, 3)
    connect(adj, 3, 5)
    connect(adj, 0, 6)
    connect(adj, 1, 7)
    connect(adj, 6, 7)
    
    # --- FACE (8-43) ---
    for i in range(8, 43):
        connect(adj, i, i+1)
    connect(adj, 43, 8)
    
    # --- HANDS (44-85) ---
    def connect_hand(offset):
        # Wrist to fingers (0 to 1, 5, 9, 13, 17)
        for finger_root in [1, 5, 9, 13, 17]:
            connect(adj, offset+0, offset+finger_root)
            # Finger segments
            for k in range(3):
                idx = finger_root + k
                connect(adj, offset+idx, offset+idx+1)
                
    connect_hand(44) # Left
    connect_hand(65) # Right
    
    # Note: We SKIP Bridge connections (Shoulder-Chin, Wrist-HandRoot)
    # because they cross the split boundary (0-43 vs 44-85).
    
    # --- Slice ---
    # Body: 0-43 (44 nodes)
    adj_body = adj[0:44, 0:44]
    
    # Hands: 44-85 (42 nodes)
    adj_hands = adj[44:86, 44:86]
    
    # --- Normalize ---
    def normalize(A):
        D = torch.sum(A, dim=1)
        D_inv_sqrt = torch.pow(D, -0.5)
        D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0.
        D_mat = torch.diag(D_inv_sqrt)
        return torch.mm(torch.mm(D_mat, A), D_mat)
        
    return normalize(adj_body), normalize(adj_hands)
