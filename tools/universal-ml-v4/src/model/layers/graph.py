import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Union, Optional

# Module-level cache: avoids recomputing identical adjacency matrices
_GRAPH_CACHE = {}

def get_cached_graph(layout: str, strategy: str, max_hop: int = 1) -> 'Graph':
    """Return a cached Graph instance, creating it only on first request."""
    key = (layout, strategy, max_hop)
    if key not in _GRAPH_CACHE:
        _GRAPH_CACHE[key] = Graph(layout=layout, strategy=strategy, max_hop=max_hop)
    return _GRAPH_CACHE[key]

class Graph:
    """
    Graph Topology generator for ST-GCN.
    Produces the normalized adjacency matrix A of shape (K, V, V).
    """
    def __init__(self, layout='mediapipe86', strategy='spatial', max_hop=1):
        self.max_hop = max_hop
        self.layout = layout
        self.strategy = strategy
        
        self.get_edge(layout)
        self.hop_dis = self.get_hop_distance(self.num_node, self.edge, max_hop=max_hop)
        self.get_adjacency(strategy)

    def __str__(self):
        return f"Graph(layout={self.layout}, nodes={self.num_node}, strategy={self.strategy})"

    def get_edge(self, layout):
        if layout == 'mediapipe86':
            self.num_node = 86
            self_link = [(i, i) for i in range(self.num_node)]
            neighbor_link = []
            
            # 1. Pose (0-7)
            pose_edges = [
                (0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7)
            ]
            neighbor_link.extend(pose_edges)
            
            # 2. Hands (LH: 44-64, RH: 65-85)
            def get_hand_edges(offset):
                edges = []
                for i in range(5):
                    base = offset + 1 + i*4
                    edges.append((offset, base))
                    for j in range(3):
                        edges.append((base + j, base + j + 1))
                return edges
                
            neighbor_link.extend(get_hand_edges(44))
            neighbor_link.extend(get_hand_edges(65))
            
            # 3. Connections
            neighbor_link.append((4, 44)) # L.Wrist to LH
            neighbor_link.append((5, 65)) # R.Wrist to RH
            
            # 4. Face (8-43)
            def connect_seq(start, count):
                return [(start + i, start + i + 1) for i in range(count - 1)]
                
            neighbor_link.extend(connect_seq(8, 10))  # Brows
            neighbor_link.extend(connect_seq(18, 8))  # Eyes
            neighbor_link.extend(connect_seq(26, 14)) # Lips
            neighbor_link.extend(connect_seq(40, 4))  # Oval
            
            neighbor_link.append((0, 40)) # Shoulder to Face Chin
            neighbor_link.append((1, 40))
            
            self.edge = self_link + neighbor_link
            self.center = 40 # Chin as a heuristic center for spatial strategy
        else:
            raise ValueError(f"Unknown layout: {layout}")

    def get_hop_distance(self, num_node, edge, max_hop=1):
        adj = np.zeros((num_node, num_node))
        for i, j in edge:
            adj[i, j] = 1
            adj[j, i] = 1
        
        hop_dis = np.zeros((num_node, num_node)) + np.inf
        transfer_mat = [np.linalg.matrix_power(adj, i) for i in range(max_hop + 1)]
        arrive_mat = (np.stack(transfer_mat) > 0)
        
        for d in range(max_hop, -1, -1):
            hop_dis[arrive_mat[d]] = d
        return hop_dis

    def get_adjacency(self, strategy):
        valid_hop = range(0, self.max_hop + 1)
        adjacency = np.zeros((self.num_node, self.num_node))
        for hop in valid_hop:
            adjacency[self.hop_dis == hop] = 1
        normalize_adjacency = self.normalize_digraph(adjacency)
        
        if strategy == 'uniform':
            A = np.zeros((1, self.num_node, self.num_node))
            A[0] = normalize_adjacency
            self.A = A
        elif strategy == 'distance':
            A = np.zeros((len(valid_hop), self.num_node, self.num_node))
            for i, hop in enumerate(valid_hop):
                A[i][self.hop_dis == hop] = normalize_adjacency[self.hop_dis == hop]
            self.A = A
        elif strategy == 'spatial':
            A = np.zeros((3, self.num_node, self.num_node))
            for i in range(self.num_node):
                for j in range(self.num_node):
                    if self.hop_dis[i, j] == 0:
                        A[0, i, j] = 1
                    elif self.hop_dis[i, j] == 1:
                        if self.hop_dis[j, self.center] > self.hop_dis[i, self.center]:
                            A[1, i, j] = 1
                        else:
                            A[2, i, j] = 1
            for k in range(3):
                A[k] = self.normalize_digraph(A[k])
            self.A = A
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def normalize_digraph(self, A):
        Dl = np.sum(A, 1) # Sum over rows (out-degree or in-degree depending on convention)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i]**(-1)
        return np.dot(Dn, A) # D^-1 * A

    def get_adjacency_matrix(self):
        return torch.tensor(self.A, dtype=torch.float32)
