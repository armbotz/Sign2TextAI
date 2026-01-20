import pytest
import torch
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.modeling.layers.common.adjacency import MediaPipe86Graph

def test_mediapipe_86_graph():
    """Test adjacency matrix generation for 86-point subset."""
    graph = MediaPipe86Graph(strategy="spatial")
    A = graph.get_adjacency_matrix()
    
    # Check Shape: (K, V, V)
    # K=3 for spatial (root, close, further), K=1 for uniform
    assert len(A.shape) == 3
    assert A.shape[1] == 86
    assert A.shape[2] == 86
    assert A.shape[0] in [1, 2] # K=2 for distance/spatial, K=1 for uniform
    
    # Check Tensor type
    assert isinstance(A, torch.Tensor)
    
    # Check if not all zeros (some connectivity exists)
    assert torch.sum(torch.abs(A)) > 0

def test_graph_strategies():
    """Test different partitioning strategies."""
    g_uni = MediaPipe86Graph(strategy="uniform")
    assert g_uni.A.shape[0] == 1
    
    g_spatial = MediaPipe86Graph(strategy="spatial")
    assert g_spatial.A.shape[0] == 2
