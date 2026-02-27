import torch
import torch.nn as nn
from typing import Dict, Any, Tuple, List, Optional
from src.core.registry import register

@register("layers", "LinearBlock")
class LinearBlock(nn.Module):
    """
    Standard Linear layer with Activation, Batchnorm and Dropout.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        in_dim = config["in_dim"]
        out_dim = config["out_dim"]
        
        activation_name = config.get("activation", "relu")
        activation_map = {"relu": nn.ReLU(), "gelu": nn.GELU()}
        activation = activation_map.get(activation_name, nn.Identity()) if activation_name else nn.Identity()
        
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim) if config.get("use_bn", True) else nn.Identity(),
            activation,
            nn.Dropout(config.get("dropout", 0.0))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, T, V, C) or (B, T, D) or (B, D)
        """
        if x.dim() == 4:
            B, T, V, C = x.shape
            x = x.view(B * T * V, C)
            x = self.net(x)
            return x.view(B, T, V, -1)
        elif x.dim() == 3:
            B, T, D = x.shape
            x = x.view(B * T, D)
            x = self.net(x)
            return x.view(B, T, -1)
        return self.net(x)

@register("layers", "GCNConv")
class GCNConv(nn.Module):
    """
    Spatial Graph Convolutional layer.
    Computes Y = Sum_k (A_k @ X @ W_k) where k is the number of partitioning subsets.
    """
    def __init__(self, in_channels: int, out_channels: int, A: torch.Tensor):
        super().__init__()
        self.register_buffer('A', A) # (K, V, V)
        self.num_subset = A.shape[0]
        
        # We use a 1x1 conv trick to mix K chunks and project to out_channels
        self.conv = nn.Conv2d(
            in_channels * self.num_subset,
            out_channels,
            kernel_size=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input x: (N, C, T, V)
        Output:  (N, C_out, T, V)
        """
        N, C, T, V = x.size()
        A = self.A
        
        # Spatial filtering: (K, V, W) x (N, C, T, W) -> (N, K, C, T, V)
        # Using standard AX order: node v receives from neighbors w
        x_stack = torch.einsum('kvw, nctw -> nkctv', A, x)
        
        # Reshape to (N, K*C, T, V) for 1x1 conv
        x_stack = x_stack.contiguous().view(N, self.num_subset * C, T, V)
        
        return self.conv(x_stack)


@register("layers", "BoneFeatureBlock")
class BoneFeatureBlock(nn.Module):
    """
    Computes bone vectors from graph edges and concatenates them to input features.
    
    For each edge (parent → child), computes: bone = position[child] - position[parent]
    and assigns it to the child node. Nodes with no parent get zero bone vectors.
    
    Input:  (B, T, V, C) where C >= 3 (first 3 channels must be x, y, z)
    Output: (B, T, V, C + 3) with bone_x, bone_y, bone_z appended
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        from src.model.layers.graph import get_cached_graph
        
        layout = config.get("graph_layout", "mediapipe86")
        strategy = config.get("graph_strategy", "spatial")
        graph = get_cached_graph(layout=layout, strategy=strategy)
        
        # Build parent mapping: for each node, which node is its parent?
        # Use the non-self edges from the graph.
        # Convention: first element in edge tuple is parent, second is child
        num_nodes = graph.num_node
        
        # Extract directed edges (exclude self-loops)
        parent_of = [-1] * num_nodes  # -1 means no parent (root)
        
        # Re-extract neighbor_link from the graph edges (exclude self-links)
        neighbor_edges = [(i, j) for i, j in graph.edge if i != j]
        
        # For bone features, we want a tree structure.
        # Build a BFS tree from center node to define parent-child direction.
        from collections import deque
        adj = [[] for _ in range(num_nodes)]
        for i, j in neighbor_edges:
            adj[i].append(j)
            adj[j].append(i)
        
        visited = [False] * num_nodes
        queue = deque([graph.center])
        visited[graph.center] = True
        
        while queue:
            node = queue.popleft()
            for neighbor in adj[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    parent_of[neighbor] = node
                    queue.append(neighbor)
        
        # Store as buffer tensors for efficient GPU indexing
        # child_indices: all nodes that have a parent
        # parent_indices: corresponding parents
        children = []
        parents = []
        for child, parent in enumerate(parent_of):
            if parent >= 0:
                children.append(child)
                parents.append(parent)
        
        self.register_buffer('child_idx', torch.tensor(children, dtype=torch.long))
        self.register_buffer('parent_idx', torch.tensor(parents, dtype=torch.long))
        self.num_nodes = num_nodes
        self.num_bones = len(children)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, V, C)
        B, T, V, C = x.shape
        
        # Extract position channels (x, y, z) — first 3 channels
        positions = x[:, :, :, :3]  # (B, T, V, 3)
        
        # Compute bone vectors: child_pos - parent_pos
        bone_features = torch.zeros(B, T, V, 3, device=x.device, dtype=x.dtype)
        bone_features[:, :, self.child_idx] = (
            positions[:, :, self.child_idx] - positions[:, :, self.parent_idx]
        )
        
        # Concatenate: (B, T, V, C) + (B, T, V, 3) → (B, T, V, C+3)
        return torch.cat([x, bone_features], dim=-1)


@register("layers", "KinematicsBlock")
class KinematicsBlock(nn.Module):
    """
    Computes/extracts velocity, acceleration, and jerk on the fly.
    Uses padding via duplicated frames to maintain time dimension T.
    Input:  (B, T, V, C) where C>=3 (x,y,z). Assumes if C>=6, channels 3:6 are vx,vy,vz.
    Output: (B, T, V, C+6) by appending accel_x,y,z and jerk_x,y,z.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, V, C = x.shape
        pos = x[:, :, :, :3]
        
        if C >= 6:
            v = x[:, :, :, 3:6]
        else:
            v_diff = torch.diff(pos, dim=1)
            # Pad first frame to keep T
            v = torch.cat([v_diff[:, :1, :, :], v_diff], dim=1)
            
        a_diff = torch.diff(v, dim=1)
        a = torch.cat([a_diff[:, :1, :, :], a_diff], dim=1)
        
        j_diff = torch.diff(a, dim=1)
        j = torch.cat([j_diff[:, :1, :, :], j_diff], dim=1)
        
        return torch.cat([x, a, j], dim=-1)


@register("layers", "RelativeCoordinatesBlock")
class RelativeCoordinatesBlock(nn.Module):
    """
    Centers specific target nodes relative to an anchor node (e.g., hand relative to wrist).
    Input:  (B, T, V, C)
    Output: (B, T, V, C+3) with relative coordinates appended.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        # list of dicts: {"anchor": int, "targets": List[int]}
        self.mappings = config.get("mappings", [])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, V, C = x.shape
        pos = x[:, :, :, :3]
        
        rel_coords = torch.zeros(B, T, V, 3, device=x.device, dtype=x.dtype)
        for mapping in self.mappings:
            anchor_idx = mapping["anchor"]
            target_indices = mapping["targets"]
            anchor_pos = pos[:, :, anchor_idx:anchor_idx+1, :]
            rel_coords[:, :, target_indices, :] = pos[:, :, target_indices, :] - anchor_pos
            
        return torch.cat([x, rel_coords], dim=-1)


@register("layers", "InteractionFeatureBlock")
class InteractionFeatureBlock(nn.Module):
    """
    Computes vector distances between key points (e.g. L_wrist to R_wrist)
    and broadcasts them to all nodes as global context.
    Input:  (B, T, V, C)
    Output: (B, T, V, C + 3 * len(interactions))
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        # list of dicts: {"source": int, "target": int}
        self.interactions = config.get("interactions", [])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, V, C = x.shape
        pos = x[:, :, :, :3]
        
        if not self.interactions:
            return x
            
        features = []
        for inter in self.interactions:
            src = inter["source"]
            tgt = inter["target"]
            vec = pos[:, :, tgt, :] - pos[:, :, src, :]  # (B, T, 3)
            # Expand to all V nodes
            vec = vec.unsqueeze(2).expand(B, T, V, 3)
            features.append(vec)
            
        return torch.cat([x] + features, dim=-1)


@register("layers", "STGCNBlock")
class STGCNBlock(nn.Module):
    """
    Spatio-Temporal Graph Convolutional Block.
    
    Structure:
    1. Spatial GCN
    2. Temporal Conv (with stride support for downsampling)
    3. Residual Connection
    
    Input format: (B, T, V, C) by default, or (B, C, T, V) if internal_format='nctv'
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        in_channels = config["in_dim"]
        out_channels = config["out_dim"]
        stride = config.get("stride", 1)
        dropout = config.get("dropout", 0.0)
        self.internal_format = config.get("internal_format", "btvc")
        
        # Load Graph Topology (cached — shared across all STGCNBlocks)
        from src.model.layers.graph import get_cached_graph
        layout = config.get("graph_layout", "mediapipe86")
        strategy = config.get("graph_strategy", "spatial")
        self.graph = get_cached_graph(layout=layout, strategy=strategy)
        A = self.graph.get_adjacency_matrix()

        # 1. Spatial GCN
        self.gcn = GCNConv(in_channels, out_channels, A)
        
        # 2. Temporal TCN
        padding = ((config.get("kernel_size", 9) - 1) // 2, 0)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                (config.get("kernel_size", 9), 1),
                (stride, 1),
                padding,
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True)
        )

        # 3. Residual
        if stride != 1 or in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()
            
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input/Output: (B, T, V, C) if internal_format='btvc', 
                      (B, C, T, V) if internal_format='nctv'
        """
        if self.internal_format == 'btvc':
            # Convert to (Batch, Channels, Time, Nodes)
            x = x.permute(0, 3, 1, 2)
        
        # Residual branch
        res = self.residual(x)
        
        # Spatial GCN
        x = self.gcn(x)
        
        # Temporal TCN
        x = self.tcn(x)
        
        # Sum + ReLU
        x = self.relu(x + res)
        
        if self.internal_format == 'btvc':
            # Convert back to (Batch, Time, Nodes, Channels)
            return x.permute(0, 2, 3, 1)
        return x


@register("layers", "PermuteBlock")
class PermuteBlock(nn.Module):
    """
    Permutes tensor dimensions. Used to convert between (B,T,V,C) and (B,C,T,V)
    at the boundaries of NCTV-format layers to avoid redundant permutations.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.order = config.get("order", [0, 3, 1, 2])  # default: BTVC -> BCTV
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(*self.order)


@register("layers", "SpatialAttentionPool")
class SpatialAttentionPool(nn.Module):
    """
    Learned attention pooling over the spatial (node/vertex) dimension.
    Instead of mean-pooling all 86 nodes equally, learns which nodes matter
    (e.g., fingers >> shoulders for sign language).
    
    Input:  (B, T, V, C)
    Output: (B, T, C)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        in_dim = config["in_dim"]
        hidden = config.get("attn_hidden", max(in_dim // 4, 16))
        
        # Small MLP: C → hidden → 1 (per node score)
        self.attn = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1, bias=False)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, V, C)
        scores = self.attn(x)               # (B, T, V, 1)
        weights = torch.softmax(scores, dim=2)  # softmax over V (nodes)
        pooled = (x * weights).sum(dim=2)    # (B, T, C)
        return pooled


@register("layers", "TemporalAttentionPool")
class TemporalAttentionPool(nn.Module):
    """
    Learned attention pooling over the temporal dimension.
    Instead of mean-pooling all timesteps equally, learns which
    timesteps matter (e.g., sign onset/apex vs hold phases).
    
    Input:  (B, T, C)
    Output: (B, C)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        in_dim = config["in_dim"]
        hidden = config.get("attn_hidden", max(in_dim // 4, 16))
        
        # Small MLP: C → hidden → 1 (per timestep score)
        self.attn = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1, bias=False)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        scores = self.attn(x)               # (B, T, 1)
        weights = torch.softmax(scores, dim=1)  # softmax over T (time)
        pooled = (x * weights).sum(dim=1)    # (B, C)
        return pooled


@register("layers", "SpatialFlattenBlock")
class SpatialFlattenBlock(nn.Module):
    """
    Flattens spatial dimensions: (B, T, V, C) -> (B, T, V*C).
    Used to bridge ST-GCN and Transformer/Conformer layers.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            return x
        B, T, V, C = x.shape
        return x.reshape(B, T, V * C)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        return x + self.pe[:, :x.size(1)]

import math


@register("layers", "TransformerBlock")
class TransformerBlock(nn.Module):
    """
    Standard Transformer Encoder Layer (Pre-Norm).
    
    Structure:
    1. Multi-Head Self-Attention
    2. Feed Forward
    
    Input/Output: (Batch, Time, Dim)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        d_model = config["in_dim"]
        nhead = config.get("num_heads", 4)
        dropout = config.get("dropout", 0.1)
        ff_dim = config.get("ff_dim", d_model * 4)
        
        # 1. Attention
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        
        # 2. Feed Forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Self-Attention (pre-norm)
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + self.drop1(attn_out)
        
        # 2. Feed Forward (pre-norm)
        x = x + self.ff(self.norm2(x))
        
        return x

@register("layers", "ConformerBlock")
class ConformerBlock(nn.Module):
    """
    Simplified Conformer Block (CNN + Transformer hybrid).
    
    Structure:
    1. Multi-Head Attention
    2. Depthwise Convolution
    3. Feed Forward
    
    Input/Output: (Batch, Time, Dim)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        d_model = config["in_dim"]
        nhead = config.get("num_heads", 4)
        dropout = config.get("dropout", 0.1)
        
        # 1. Attention
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        
        # 2. Convolution Module (Depthwise)
        kernel_size = config.get("cnn_kernel_size", 31)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, 1),
            nn.GLU(dim=1),
            nn.Conv1d(d_model, d_model, kernel_size, padding=(kernel_size - 1) // 2, groups=d_model),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, 1),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)
        
        # 3. Feed Forward
        ff_dim = config.get("ff_dim", d_model * 4)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm architecture
        
        # 1. Attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # 2. Conv
        x_norm = self.norm2(x).transpose(1, 2) # (B, D, T)
        conv_out = self.conv(x_norm).transpose(1, 2) # (B, T, D)
        x = x + conv_out
        
        # 3. Feed Forward
        ff_out = self.ff(self.norm3(x))
        x = x + ff_out
        
        return x

@register("layers", "PositionalEncoding")
class PositionalEncodingLayer(nn.Module):
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.pe = PositionalEncoding(config["in_dim"], config.get("max_len", 5000))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe(x)

@register("layers", "GlobalPoolBlock")
class GlobalPoolBlock(nn.Module):
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.mode = config.get("mode", "mean")
        self.dims = config.get("dims", [1, 2])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "mean":
            return torch.mean(x, dim=self.dims)
        elif self.mode == "max":
            result = x
            for d in sorted(self.dims, reverse=True):
                result = torch.max(result, dim=d).values
            return result
        elif self.mode == "flatten":
            return x.flatten(start_dim=1)
        else:
            raise ValueError(f"Unknown pool mode: {self.mode}")
