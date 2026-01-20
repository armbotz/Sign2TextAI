import torch
import torch.nn as nn
from src.modeling.layers.common.graph import GCNConv, MediaPipe86Graph

def test_gcn_conv_forward():
    """Verify GCN Conv preserves shape (N, C, T, V) -> (N, C_out, T, V)."""
    # 1. Setup
    graph = MediaPipe86Graph()
    A = graph.get_adjacency_matrix() # (3, 86, 86)
    
    in_channels = 10
    out_channels = 64
    V = 86
    T = 50
    N = 2
    
    # 2. Model
    gcn = GCNConv(in_channels, out_channels, A)
    
    # 3. Input (N, C, T, V)
    x = torch.randn(N, in_channels, T, V)
    
    # 4. Forward
    out, A_out = gcn(x)
    
    # 5. Assertions
    assert out.shape == (N, out_channels, T, V)
    assert A_out.shape == (3, V, V) # Should return A (or adaptive A)
