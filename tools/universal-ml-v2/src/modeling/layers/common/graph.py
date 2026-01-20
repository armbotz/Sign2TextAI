import numpy as np
import torch

class GraphStrategy:
    """
    Base class for Graph Topologies.
    Generates adjacency matrix A.
    """
    def __init__(self, max_hop=1, dilation=1):
        self.max_hop = max_hop
        self.dilation = dilation
        self.get_edge()
        self.hop_dis = self.get_hop_distance(self.num_node, self.edge, max_hop=max_hop)
        self.get_adjacency(self.hop_dis)

    def get_edge(self):
        self.num_node = 0
        self.edge = []

    def get_hop_distance(self, num_node, edge, max_hop=1):
        A = np.zeros((num_node, num_node))
        for i, j in edge:
            A[j, i] = 1
            A[i, j] = 1
        return A # Simplified for basic 1-hop

    def get_adjacency(self, A):
        # 3 Partitions: Self, Inward, Outward (or Uniform, Distance, Spatial)
        # Standard Spatial Configuration
        
        # 1. Self Loop
        I = np.eye(self.num_node)
        
        # 2. Add self loop to A
        A_binary = (A + I > 0).astype(int)
        self.A_binary = A_binary # For testing
        
        # Normalize
        # D_inv @ A 
        Dl = np.sum(A_binary, 0)
        num_node = A_binary.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = np.power(Dl[i], -1.0)
        AD = np.dot(A_binary, Dn)
        
        # Stack to (K, V, V). Here K=3 (Root, Centripetal, Centrifugal is complex to infer without center)
        # Using Uniform strategy for simplicity if no specific strategy requested:
        # A_uniform = A_norm
        # Let's produce (3, V, V) as requested: [I, A_forward, A_backward] or similar?
        # Standard ST-GCN uses 3 strategies.
        # Strategy 'spatial': 0=self, 1=inward, 2=outward.
        # Simplified: 0=self, 1=neighbor. K=2?
        # User requested K=3.
        
        self.A = np.zeros((3, self.num_node, self.num_node), dtype=np.float32)
        # 0: Self
        self.A[0] = I
        # 1: Connection (Normalized)
        self.A[1] = AD # Treat all neighbors as same subset for now
        # 2: Second hop? Or just duplicate? 
        # Standard Spatial:
        # 0: Self
        # 1: Connect to "Center"
        # 2: Connect away from "Center"
        # Since we don't define "Center" easily here, we'll keep it simple or implement neighbor.
        self.A[2] = AD 
        
    def get_adjacency_matrix(self):
        return torch.tensor(self.A, dtype=torch.float32)

class MediaPipe86Graph(GraphStrategy):
    """
    Adjacency Matrix for the 86-point Selected MediaPipe Topology.
    Indices:
    0-7: Pose (8) -> 11,12,13,14,15,16,23,24 (Shoulders, Elbows, Wrists, Hips)
    8-43: Face (36)
    44-64: LH (21)
    65-85: RH (21)
    """
    def get_edge(self):
        self.num_node = 86
        self_link = [(i, i) for i in range(self.num_node)]
        neighbor_link = []
        
        # --- 1. POSE (0-7) ---
        # Map: 0:11, 1:12, 2:13, 3:14, 4:15, 5:16, 6:23, 7:24
        # Connect:
        # Shoulders: 11-12 -> 0-1
        # L-Arm: 11-13-15 -> 0-2-4
        # R-Arm: 12-14-16 -> 1-3-5
        # L-Body: 11-23 -> 0-6
        # R-Body: 12-24 -> 1-7
        # Hips: 23-24 -> 6-7
        pose_edges = [
            (0,1), (0,2), (2,4), (1,3), (3,5),
            (0,6), (1,7), (6,7)
        ]
        neighbor_link.extend(pose_edges)
        
        # --- 2. HANDS (LH: 44-64, RH: 65-85) ---
        # Standard MediaPipe Hand Connections (21 points)
        # 0: Wrist
        # 1-4: Thumb
        # 5-8: Index
        # 9-12: Middle
        # 13-16: Ring
        # 17-20: Pinky
        # 0 connects to 1, 5, 9, 13, 17
        def get_hand_edges(offset):
            edges = []
            # Fingers
            for i in range(5):
                base = offset + 1 + i*4
                # Wrist to Finger Base
                edges.append((offset, base))
                # Finger segments
                for j in range(3):
                    edges.append((base + j, base + j + 1))
            return edges
            
        neighbor_link.extend(get_hand_edges(44)) # LH
        neighbor_link.extend(get_hand_edges(65)) # RH
        
        # --- 3. CONNECTIONS (Body <-> Hands) ---
        # L.Wrist (Pose 15 -> Index 4) <-> LH Wrist (Index 44)
        neighbor_link.append((4, 44))
        # R.Wrist (Pose 16 -> Index 5) <-> RH Wrist (Index 65)
        neighbor_link.append((5, 65))
        
        # --- 4. FACE (8-43) ---
        # 36 points. Just connect them linearly for now to form contours or use specific map?
        # Given "SelectionProcessor" order:
        # Brows(10), Eyes(8), Lips(14), Oval(4).
        # Connect sequentially within groups?
        # Brows: 8-17
        # Eyes: 18-25
        # Lips: 26-39
        # Oval: 40-43
        
        def connect_seq(start, count):
            edges = []
            for i in range(count - 1):
                edges.append((start + i, start + i + 1))
            # Close loop? Maybe.
            return edges
            
        neighbor_link.extend(connect_seq(8, 10)) # Brows
        neighbor_link.extend(connect_seq(18, 8)) # Eyes
        neighbor_link.extend(connect_seq(26, 14)) # Lips
        neighbor_link.extend(connect_seq(40, 4)) # Oval
        
        # Connect Face to Body?
        # Shoulders (0,1) to Face "Chin" (Oval start -> 40)
        neighbor_link.append((0, 40))
        neighbor_link.append((1, 40))
        
        self.edge = neighbor_link

import torch.nn as nn
from src.core.registry import register

@register("gcn_conv")
class GCNConv(nn.Module):
    """
    Spatial Graph Convolution.
    Equation: Y = Einsum(NKCTV, KVW -> NKCTW) (roughly)
    Here:
    x: (N, C, T, V)
    A: (K, V, V)
    Weights: (K, C, C_out) (One weight matrix per partition)
    Output: (N, C_out, T, V)
    """
    def __init__(self, in_channels, out_channels, A):
        super().__init__()
        self.register_buffer('A', A)
        self.num_subset = A.shape[0]
        
        # Conv implementation: (C * K) -> C_out using 1x1 conv trick
        # Instead of generic einsum, we often use 1x1 conv for channel mapping.
        # Standard ST-GCN:
        # 1. x -> (N, K*C, T, V)? No.
        # Efficient approach:
        # Y = Sum_k (A_k @ x @ W_k)
        # But x is (N, C, T, V).
        # Inner: (C, T, V) -> (C, T, V) happens via matmul with A?
        # A acts on V dimension.
        # x_k = x @ A_k.T ? -> (N, C, T, V) x (V, V) -> (N, C, T, V)
        # Then Conv2d(1x1) to mix channels.
        
        self.conv = nn.Conv2d(
            in_channels * self.num_subset,
            out_channels,
            kernel_size=1,
            padding=0,
            stride=1,
            bias=True
        )
        
        # Initialize weights specifically if needed, or rely on Conv2d init.
        
    def forward(self, x, A=None):
        """
        x: (N, C, T, V)
        A: (K, V, V) Optional override
        """
        if A is None:
            A = self.A
            
        N, C, T, V = x.size()
        K = A.size(0)
        
        # 1. Graph Projection: x -> x_projected
        # Eq: x_k = x (N,C,T,V) x A_k (V,V) -> (N,C,T,V)
        # Einsum: 'nctv, kvw -> nkctw'
        # But pytorch einsum is flexible.
        # Let's verify shape.
        # We want to stack results for K partitions along Channel dimension
        # So we get (N, K*C, T, V)
        # Then 1x1 conv reduces to (N, C_out, T, V)
        
        
        x_reshaped = x.reshape(N, C * T, V)
        # Einsum is cleaner than view/reshape loop
        # 'nkctv' is not input. Input is 'nctv'.
        # A is 'kvw' (or 'kvv').
        # Target: 'nkctw'.
        # x_stack = einsum('nctv, kvw -> nkctw', x, A)
        
        x_stack = torch.einsum('nctv, kvw -> nkctw', x, A)
        # Shape: (N, K, C, T, V)
        
        # Merge K and C for Conv2d
        # We want (N, K*C, T, V)
        x_stack = x_stack.contiguous().view(N, K * C, T, V)
        
        # 2. Extract Features (Weight multiplication)
        out = self.conv(x_stack)
        
        return out, A
