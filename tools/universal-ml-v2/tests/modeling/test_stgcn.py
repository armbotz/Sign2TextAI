import torch
import torch.nn as nn
from src.modeling.layers.blocks.stgcn import STGCNBlock
from src.modeling.layers.common.graph import MediaPipe86Graph

def test_stgcn_block_forward():
    """Verify STGCN Block (GCN + TCN + Residual)."""
    graph = MediaPipe86Graph()
    A = graph.get_adjacency_matrix()
    
    in_channels = 64
    out_channels = 64
    kernel_size = 9 # Temporal kernel
    stride = 1
    
    block = STGCNBlock(in_channels, out_channels, kernel_size, stride, A=A)
    
    # Input (N, C, T, V)
    N, C, T, V = 2, 64, 50, 86
    x = torch.randn(N, C, T, V)
    
    out = block(x)
    
    # Output shape should be (N, out_channels, T, V) (if stride=1)
    assert out.shape == (N, out_channels, T, V)
    
def test_stgcn_block_stride():
    """Verify STGCN with stride=2 halves the temporal dimension."""
    graph = MediaPipe86Graph()
    A = graph.get_adjacency_matrix()
    
    block = STGCNBlock(64, 64, kernel_size=9, stride=2, A=A)
    x = torch.randn(2, 64, 50, 86)
    out = block(x)
    
    # T=50 -> T=25 (approx)
    assert out.shape[2] == 25
