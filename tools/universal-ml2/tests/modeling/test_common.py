import pytest
import torch
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.modeling.layers.common.graph import GraphConv
from src.modeling.layers.common.attention import MultiHeadSelfAttention, RelPosEnc

def test_graph_conv():
    """Test Spatial Graph Convolution."""
    # Input: (Batch, Channels, Vertices, Time) 
    # ST-GCN usually expects (N, C, V, T)
    x = torch.randn(2, 64, 25, 100)
    # Adjacency: (K, V, V). For test, random.
    A = torch.randn(3, 25, 25)
    
    gcn = GraphConv(in_channels=64, out_channels=128, kernel_size=3) # kernel_size here is K dim of A
    
    out = gcn(x, A)
    assert out.shape == (2, 128, 25, 100)

def test_rel_pos_enc():
    """Test Relative Positional Encoding."""
    # (Batch, Time, Dim)
    x = torch.randn(2, 50, 32)
    pe = RelPosEnc(d_model=32, max_len=100)
    out = pe(x)
    assert out.shape == (2, 50, 32)
    
def test_mhsa():
    """Test Multi-Head Self Attention."""
    # (Batch, Time, Dim)
    x = torch.randn(2, 20, 32)
    # 4 heads -> 8 dim per head
    mhsa = MultiHeadSelfAttention(d_model=32, num_heads=4)
    
    out = mhsa(x)
    assert out.shape == (2, 20, 32)
