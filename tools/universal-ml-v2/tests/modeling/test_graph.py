import torch
import pytest
import numpy as np
from src.modeling.layers.common.graph import MediaPipe86Graph, GraphStrategy

def test_graph_strategy_tensor_shape():
    """Verify the adjacency matrix shape is (K, V, V)."""
    graph = MediaPipe86Graph() # Default strategy
    A_tensor = graph.get_adjacency_matrix()
    
    assert isinstance(A_tensor, torch.Tensor)
    # K=3 (spatial, temporal, self? or inward/outward/self), V=86
    # Typically ST-GCN uses 3 partitions: root, centripetal, centrifugal
    assert A_tensor.shape == (3, 86, 86)
    
def test_graph_connectivity_sanity():
    """Verify critical connections exist (e.g. Elbow->Wrist)."""
    graph = MediaPipe86Graph()
    A = graph.A_binary # Access raw binary matrix
    
    # Check shape
    assert A.shape == (86, 86)
    
    # Verify Self-loops (diagonal)
    for i in range(86):
        assert A[i, i] == 1, f"Node {i} missing self-loop"
        
    # Verify Hand Connectivity (Standard 21 points)
    # LH is 44-64. Wrist is 44. ThumbCMC is 45.
    # 0->1 is 44->45
    assert A[44, 45] == 1 or A[45, 44] == 1
    
    # Verify Pose Connectivity (Shoulder -> Elbow)
    # L.Shoulder(11 -> 0) -> L.Elbow(13 -> 2)
    assert A[0, 2] == 1 or A[2, 0] == 1

def test_inter_part_connectivity():
    """Verify Wrists connect to Hands."""
    graph = MediaPipe86Graph()
    A = graph.A_binary
    
    # Pose L.Wrist (idx 4) -> LH Wrist (idx 44)
    assert A[4, 44] == 1 or A[44, 4] == 1
    
    # Pose R.Wrist (idx 5) -> RH Wrist (idx 65)
    assert A[5, 65] == 1 or A[65, 5] == 1
