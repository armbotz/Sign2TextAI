import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple, Union, Optional
from src.core.registry import register
import torch.nn.functional as F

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
            x = x.reshape(B * T * V, C)
            x = self.net(x)
            return x.reshape(B, T, V, -1)
        elif x.dim() == 3:
            B, T, D = x.shape
            x = x.reshape(B * T, D)
            x = self.net(x)
            return x.reshape(B, T, -1)
        return self.net(x)

@register("layers", "FlattenSpatialBlock")
class FlattenSpatialBlock(nn.Module):
    """
    Collapses the spatial dimensions (V, C) into a single feature vector per time step.
    Input: (B, T, V, C) or (B, N, C, T, V)
    Output: (B, T, V*C) or (B, T, N*C*V) respectively
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            B, T, V, C = x.shape
            return x.reshape(B, T, V * C)
        elif x.dim() == 5:
            B, N, C, T, V = x.shape
            # (B, N, C, T, V) -> (B, T, N*C*V)
            # N is subsets (e.g. from GCN), mostly we just encounter 4D anyway
            x = x.permute(0, 3, 1, 2, 4).reshape(B, T, -1)
            return x
        else:
            raise ValueError(f"FlattenSpatialBlock expected 4D or 5D tensor, got {x.dim()}D")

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
        
        # self.conv.weight is (out_C, K * C, 1, 1). We divide it into K chunks of (out_C, C, 1, 1).
        # This mathematically replicates self.conv without building a 5D intermediate tensor `nkctv`.
        weight_chunks = torch.split(self.conv.weight, C, dim=1)
        
        out = None
        for k in range(self.num_subset):
            # 1. Transform spatial neighbors for subset K 
            # (V, W) @ (N, C, T, W) -> (N, C, T, V)
            x_k = torch.einsum('vw, nctw -> nctv', self.A[k], x)
            if not x_k.is_contiguous():
                x_k = x_k.contiguous()
            
            # 2. Apply the K-th portion of the 1x1 Conv2D projection
            x_k = F.conv2d(x_k, weight_chunks[k])
            
            if out is None:
                out = x_k
            else:
                out = out + x_k
                
        # 3. Add original conv bias if it exists
        if self.conv.bias is not None:
            out = out + self.conv.bias.view(1, -1, 1, 1)
            
        return out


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
        self.force_recompute = config.get("force_recompute", False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, V, C = x.shape
        pos = x[:, :, :, :3]
        
        # Identify padding frames (where pos is entirely zeros)
        # Summing abs over V and C dims. If < 1e-6, it's a padding frame.
        valid_mask = (torch.abs(pos).sum(dim=(2, 3), keepdim=True) > 1e-6).to(x.dtype)
        
        if C >= 6 and not self.force_recompute:
            v = x[:, :, :, 3:6]
        else:
            v_diff = torch.diff(pos, dim=1)
            # Pad first frame to keep T
            v = torch.cat([v_diff[:, :1, :, :], v_diff], dim=1)
            
        v = v * valid_mask  # Zero out velocity at padding frames (removes drop-off spike)
            
        a_diff = torch.diff(v, dim=1)
        a = torch.cat([a_diff[:, :1, :, :], a_diff], dim=1)
        
        a = a * valid_mask  # Zero out acceleration at padding frames
        
        j_diff = torch.diff(a, dim=1)
        j = torch.cat([j_diff[:, :1, :, :], j_diff], dim=1)
        
        j = j * valid_mask  # Zero out jerk at padding frames
        
        return torch.cat([x, a, j], dim=-1)

@register("layers", "FeatureNormalizationBlock")
class FeatureNormalizationBlock(nn.Module):
    """
    Standardizes engineered features per-channel independently across the batch.
    Prevents scaling issues between raw coordinates, velocities, and jerks without 
    distorting the relative spatial graph of the physical landmarks.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        in_dim = config["in_dim"]
        self.bn = nn.BatchNorm1d(in_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            B, T, V, C = x.shape
            x_flat = x.view(-1, C)
            x_norm = self.bn(x_flat)
            return x_norm.view(B, T, V, C)
        elif x.dim() == 3:
            B, T, C = x.shape
            x_flat = x.view(-1, C)
            x_norm = self.bn(x_flat)
            return x_norm.view(B, T, C)
        return self.bn(x)


@register("layers", "PoseInvarianceBlock")
class PoseInvarianceBlock(nn.Module):
    """
    Geometric normalization layer that makes the model invariant to camera position, 
    and scale using the shoulder line as a reference.
    
    1. Centering: Offsets all landmarks so the mid-shoulder (neck) is at (0, 0).
    2. Scaling: Resizes the skeleton based on the robust median shoulder width.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        # Defaults for mediapipe86 layout
        self.l_shoulder_idx = config.get("l_shoulder_idx", 0)
        self.r_shoulder_idx = config.get("r_shoulder_idx", 1)
        self.scale_target = config.get("scale_target", 1.0)
        self.robust_scaling = config.get("robust_scaling", True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, V, C)
        B, T, V, C = x.shape
        
        # 1. Centering (on Neck)
        # neck = average of shoulders: (B, T, 2)
        l_sh = x[:, :, self.l_shoulder_idx, :2]
        r_sh = x[:, :, self.r_shoulder_idx, :2]
        neck = (l_sh + r_sh) / 2.0
        
        # Center all landmarks: subract neck from every point
        # (B, T, V, 2) - (B, T, 1, 2)
        x_centered = x.clone() # Clone to avoid in-place modification of input
        x_centered[:, :, :, :2] = x[:, :, :, :2] - neck.unsqueeze(2)
        
        # 2. Scaling (Shoulder Width)
        # Calculate shoulder width (distance between shoulders)
        l_sh_c = x_centered[:, :, self.l_shoulder_idx, :2]
        r_sh_c = x_centered[:, :, self.r_shoulder_idx, :2]
        widths = torch.norm(r_sh_c - l_sh_c, dim=-1) # (B, T)
        
        # Mask out padding zeros (widths < 1e-6) to avoid the padding ruining the average
        masked_widths = widths.clone()
        masked_widths[widths < 1e-6] = float('nan')
        
        # Use sequence-level mean to calculate one constant scale factor per video.
        # This prevents random frame-to-frame stretching which would ruin Kinematics (velocity).
        # We avoid nanmedian as it has known instability on certain CUDA versions.
        seq_widths = torch.nanmean(masked_widths, dim=1, keepdim=True)
        
        # If a whole video is empty (all NaN), fallback to scale_target (gives factor 1.0)
        seq_widths = torch.nan_to_num(seq_widths, nan=self.scale_target)
        
        # STRICT BOUND: Prevent exploding scale_factor. Since the dataset min is ~0.26, 
        # any width below 0.1 is pure noise or a failed detection.
        seq_widths = torch.clamp(seq_widths, min=0.1)
        
        scale_factors = self.scale_target / seq_widths # (B, 1)
        
        # Apply scaling to all spatial channels (first 6: x,y,z,vx,vy,vz)
        spatial_channels = min(C, 6) 
        x_centered[:, :, :, :spatial_channels] *= scale_factors.unsqueeze(-1).unsqueeze(-1)

        return x_centered



@register("layers", "HandAnglesBlock")
class HandAnglesBlock(nn.Module):
    """
    Computes interior knuckle angles via Dot Product / Magnitude, and Palm Normal Vectors via Cross Product.
    Extracts 15 interior angles and 3 normal coordinates per hand.
    Added Channels: 18 (assigned locally to hand nodes, 0 otherwise)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.left_base = 44
        self.right_base = 65
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, V, C = x.shape
        pos = x[..., :3]
        
        def compute_hand_features(base_idx):
            # Normal Vector
            v1 = pos[:, :, base_idx + 5] - pos[:, :, base_idx]
            v2 = pos[:, :, base_idx + 17] - pos[:, :, base_idx]
            normal = torch.cross(F.normalize(v1, dim=-1, eps=1e-6), F.normalize(v2, dim=-1, eps=1e-6), dim=-1)
            
            # Interior Angles
            chains = [[0,1,2,3,4], [0,5,6,7,8], [0,9,10,11,12], [0,13,14,15,16], [0,17,18,19,20]]
            angles = []
            for chain in chains:
                for j in range(len(chain) - 2):
                    A = pos[:, :, base_idx + chain[j]]
                    B_node = pos[:, :, base_idx + chain[j+1]]
                    C_node = pos[:, :, base_idx + chain[j+2]]
                    vec1 = F.normalize(A - B_node, dim=-1, eps=1e-6)
                    vec2 = F.normalize(C_node - B_node, dim=-1, eps=1e-6)
                    cosine = torch.sum(vec1 * vec2, dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
                    angles.append(torch.acos(cosine).unsqueeze(-1))
                    
            return torch.cat([normal] + angles, dim=-1)
            
        out_feats = torch.zeros((B, T, V, 18), device=x.device, dtype=x.dtype)
        # Assign to hand nodes explicitly
        out_feats[:, :, self.left_base:self.left_base+21] = compute_hand_features(self.left_base).unsqueeze(2)
        out_feats[:, :, self.right_base:self.right_base+21] = compute_hand_features(self.right_base).unsqueeze(2)
        
        return torch.cat([x, out_feats], dim=-1)

@register("layers", "PinchDistancesBlock")
class PinchDistancesBlock(nn.Module):
    """
    Computes Euclidean distances between the thumb tip and the other 4 fingertips.
    Broadcasts the scalar topologies to the entire graph so body nodes know micro-finger states.
    Added Channels: 8
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.left_thumb = 48
        self.left_tips = [52, 56, 60, 64]
        self.right_thumb = 69
        self.right_tips = [73, 77, 81, 85]
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, V, C = x.shape
        pos = x[..., :3]
        
        pinches = []
        for tip in self.left_tips:
            pinches.append(torch.norm(pos[:, :, self.left_thumb] - pos[:, :, tip], dim=-1, keepdim=True))
        for tip in self.right_tips:
            pinches.append(torch.norm(pos[:, :, self.right_thumb] - pos[:, :, tip], dim=-1, keepdim=True))
            
        pinch_tensor = torch.cat(pinches, dim=-1).unsqueeze(2).expand(B, T, V, 8)
        return torch.cat([x, pinch_tensor], dim=-1)

@register("layers", "EnergyFeatureBlock")
class EnergyFeatureBlock(nn.Module):
    """
    Computes absolute velocity magnitudes (Kinetic Energy) per node natively and 
    extracts the Right/Left Wrist speed differential to capture Asymmetrical Dominance phase.
    Added Channels: 2
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.left_wrist = 4
        self.right_wrist = 5
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, V, C = x.shape
        pos = x[..., :3]
        
        v_diff = torch.diff(pos, dim=1)
        v = torch.cat([v_diff[:, :1, :, :], v_diff], dim=1)
        energy = torch.norm(v, dim=-1, keepdim=True)
        
        phase_delta = (energy[:, :, self.right_wrist] - energy[:, :, self.left_wrist]).unsqueeze(2).expand(B, T, V, 1)
        
        return torch.cat([x, energy, phase_delta], dim=-1)


@register("layers", "RelativeCoordinatesBlock")
class RelativeCoordinatesBlock(nn.Module):
    """
    Centers specific target nodes relative to an anchor node (e.g., hand relative to wrist).
    Input:  (B, T, V, C)
    Output: (B, T, V, C+3) with relative coordinates appended.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        mappings = config.get("mappings", [])
        
        # Register targets as buffers so they automatically move to the correct GPU
        self.mappings = []
        for i, mapping in enumerate(mappings):
            anchor = mapping["anchor"]
            targets = mapping["targets"]
            
            # Register buffer for this specific mapping's targets
            buffer_name = f"mapping_targets_{i}"
            self.register_buffer(buffer_name, torch.tensor(targets, dtype=torch.long))
            
            self.mappings.append({
                "anchor": anchor,
                "targets_buffer_name": buffer_name
            })

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, V, C = x.shape
        pos = x[:, :, :, :3]
        
        rel_coords = torch.zeros(B, T, V, 3, device=x.device, dtype=x.dtype)
        for mapping in self.mappings:
            anchor_idx = mapping["anchor"]
            # Retrieve the targets tensor which matches x's device
            target_indices = getattr(self, mapping["targets_buffer_name"])
            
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

@register("layers", "ChannelAttentionBlock")
class ChannelAttentionBlock(nn.Module):
    """
    Squeeze-and-Excitation (SE) style Channel Attention.
    Because CTR-GCN extracts a mathematically independent topology matrix per 
    channel, this module dynamically grades those topologies, assigning high 
    weights to mathematically useful channels (e.g. index-to-thumb pinches) 
    while suppressing irrelevant noise geometries.
    Input/Output: (Batch, Time, Vertices, Channels) or (Batch, Time, Channels)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        in_dim = config["in_dim"]
        reduction = config.get("reduction", 4)
        hidden = max(in_dim // reduction, 4)
        
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, in_dim),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Squeeze: Global Average Pool everything except the Channel dimension
        if x.dim() == 4:
            # x: (B, T, V, C) -> Pool T and V -> (B, C)
            pooled = x.mean(dim=(1, 2))
            weights = self.mlp(pooled)
            weights = weights.unsqueeze(1).unsqueeze(2) # (B, 1, 1, C)
        elif x.dim() == 3:
            # x: (B, T, C) -> Pool T -> (B, C)
            pooled = x.mean(dim=1)
            weights = self.mlp(pooled)
            weights = weights.unsqueeze(1) # (B, 1, C)
        else:
            return x
            
        return x * weights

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
        # x: (B, T, D) or (B, T, V, D)
        # Sequence slicing happens on dimension 1
        T = x.size(1)
        pe_slice = self.pe[:, :T]
        
        if x.dim() == 4:
            # Expand PE to match (B, T, V, D) by introducing V dimension
            pe_slice = pe_slice.unsqueeze(2)
            
        return x + pe_slice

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

@register("layers", "MSTCNBlock")
class MSTCNBlock(nn.Module):
    """
    Multi-Scale Temporal Convolutional Network (MS-TCN).
    Utilizes exponentially dilated 1D convolutions to capture a massive temporal 
    receptive field in linear O(N) time. Completely replaces Transformers for speed.
    Input: (B, T, C) -> Output: (B, T, C_out)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        in_dim = config["in_dim"]
        self.out_dim = config.get("out_dim", in_dim)
        dropout = config.get("dropout", 0.0)
        dilations = config.get("dilations", [1, 2, 4, 8])
        
        self.branches = nn.ModuleList()
        # Create parallel branches for each dilation scale
        branch_dim = self.out_dim // len(dilations)
        self.in_proj = nn.Conv1d(in_dim, self.out_dim, 1)
        
        for d in dilations:
            self.branches.append(
                nn.Sequential(
                    # 1. Depthwise Convolutions (Fast C++ paths, constant channel count)
                    nn.Conv1d(self.out_dim, self.out_dim, kernel_size=3, padding=d, dilation=d, groups=self.out_dim),
                    # 2. Pointwise channel reduction block
                    nn.Conv1d(self.out_dim, branch_dim, kernel_size=1),
                    nn.BatchNorm1d(branch_dim),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout)
                )
            )
        
        self.out_proj = nn.Conv1d(branch_dim * len(dilations), self.out_dim, 1)
        self.residual = nn.Conv1d(in_dim, self.out_dim, 1) if in_dim != self.out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        x_t = x.permute(0, 2, 1) # (B, C, T) required for Conv1d
        
        proj = self.in_proj(x_t)
        
        branch_outs = []
        for branch in self.branches:
            branch_outs.append(branch(proj))
            
        # Concatenate multi-scale representations back together
        concat_out = torch.cat(branch_outs, dim=1) 
        out = self.out_proj(concat_out)
        
        res = self.residual(x_t)
        out = F.relu(out + res)
        
        return out.permute(0, 2, 1).contiguous()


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
        orig_shape = x.shape
        is_4d = x.dim() == 4
        
        if is_4d:
            B, T, V, C = x.shape
            # Treat each node as its own independent sequence for temporal modeling
            # (B, T, V, C) -> (B, V, T, C) -> (B*V, T, C)
            x = x.transpose(1, 2).reshape(B * V, T, C)
            
        # Pre-norm architecture
        
        # 1. Attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # 2. Conv
        x_norm = self.norm2(x).transpose(1, 2) # (B*V, D, T)
        conv_out = self.conv(x_norm).transpose(1, 2) # (B*V, T, D)
        x = x + conv_out
        
        # 3. Feed Forward
        ff_out = self.ff(self.norm3(x))
        x = x + ff_out
        
        if is_4d:
            # Rehydrate the exact original topology: (B*V, T, C) -> (B, V, T, C) -> (B, T, V, C)
            x = x.reshape(B, V, T, -1).transpose(1, 2)
            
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

@register("layers", "GraphMixerBlock")
class GraphMixerBlock(nn.Module):
    """
    MLP-Mixer style Linear Graph Routing.
    Uses einsum and contiguous memory alignments to perform cross-node mapping (V -> V) 
    efficiently without generating memory fragmentation or PyTorch overhead limiters.
    Input: (B, T, V, C)
    Output: (B, T, V, C_out)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        in_dim = config["in_dim"]
        out_dim = config.get("out_dim", in_dim)
        v_nodes = config.get("num_nodes", 86)
        dropout = config.get("dropout", 0.0)
        
        self.spatial_weight = nn.Parameter(torch.eye(v_nodes))
        self.spatial_bias = nn.Parameter(torch.zeros(v_nodes))
        
        # Initialize with Graph Adjacency Matrix
        layout = config.get("graph_layout", "mediapipe86")
        strategy = config.get("graph_strategy", "spatial")
        
        if layout:
            try:
                from src.model.layers.graph import get_cached_graph
                graph = get_cached_graph(layout=layout, strategy=strategy)
                A_sum = torch.tensor(graph.A, dtype=torch.float32).sum(dim=0)
                A_sum = A_sum / (A_sum.sum(dim=-1, keepdim=True) + 1e-6)
                
                if A_sum.shape == self.spatial_weight.shape:
                    self.spatial_weight.data.copy_(A_sum)
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning(f"Graph '{layout}' initialization failed: {e}")
            
        self.norm1 = nn.LayerNorm(in_dim)
        self.spatial_drop = nn.Dropout(dropout)
        
        # 2. Channel Mixing (C -> C_out)
        self.channel_mix = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Residual connection if dims match
        self.residual = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, V, C)
        res = self.residual(x)
        
        # 1. Spatial Mix: (B, T, V, C) x (V, V) -> (B, T, V, C)
        # Using einsum eliminates all .transpose() memory copies over 8 million elements!
        x_s = self.norm1(x)
        x_s = torch.einsum('btvc, wv -> btwc', x_s, self.spatial_weight)
        x_s = x_s + self.spatial_bias.view(1, 1, -1, 1)
        x_s = self.spatial_drop(x_s)
        x = x + x_s # short residual
        
        # 2. Channel Mix
        x = res + self.channel_mix(x)
        
        return x
        return x

@register("layers", "CTRGCNBlock")
class CTRGCNBlock(nn.Module):
    """
    Channel-Wise Topology Refinement Graph Convolution.
    Learns a mathematically independent V_in -> V_out topology matrix PER feature channel.
    This replaces rigid graph connectivity with hyper-dynamic routing that inherently solves sparse padding.
    Input: (B, T, V, C) -> Output: (B, T, V, C_out)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        in_dim = config["in_dim"]
        out_dim = config.get("out_dim", in_dim)
        v_nodes = config.get("num_nodes", 86)
        dropout = config.get("dropout", 0.0)
        
        # 1. Feature depth projection
        self.conv = nn.Conv2d(in_dim, out_dim, 1)
        
        # 2. The core CTR-GCN innovation: independent topologies per channel
        # Weights matrix shape: (out_channels, nodes, nodes)
        self.topology_weights = nn.Parameter(torch.randn(out_dim, v_nodes, v_nodes) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_dim, 1, 1))

        self.bn = nn.BatchNorm2d(out_dim)
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        
        # Residual connection if channels change
        self.residual = nn.Conv2d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, V, C = x.shape
        x_perm = x.permute(0, 3, 1, 2) # (B, C, T, V)
        
        # Linear projection
        proj = self.conv(x_perm) # (B, C_out, T, V)
        
        # Channel-specific topological routing via Einstein Summation
        # b: batch, c: channel, t: time, v: node_in, w: node_out
        out = torch.einsum('bctv,cvw->bctw', proj, self.topology_weights)
        
        out = out + self.bias
        out = self.bn(out)
        out = self.activation(out)
        out = self.dropout(out)
        
        res = self.residual(x_perm)
        out = out + res
        
        return out.permute(0, 2, 3, 1).contiguous()

@register("layers", "TemporalPoolBlock")
class TemporalPoolBlock(nn.Module):
    """
    Applies 1D pooling over the temporal (T) dimension to compress sequence length.
    Supports either 'max' or 'avg' pooling on inputs of shape (B, T, V, C) or (B, T, C).
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.stride = config.get("stride", 2)
        self.pool_type = config.get("pool_type", "max")
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride <= 1:
            return x
            
        if x.dim() == 4:
            # x: (B, T, V, C) -> (B, C, V, T)
            x_p = x.permute(0, 3, 2, 1)
            if self.pool_type == "max":
                x_p = F.max_pool2d(x_p, kernel_size=(1, self.stride), stride=(1, self.stride))
            else:
                x_p = F.avg_pool2d(x_p, kernel_size=(1, self.stride), stride=(1, self.stride))
            # x_p: (B, C, V, T') -> (B, T', V, C)
            return x_p.permute(0, 3, 2, 1)
            
        elif x.dim() == 3:
            # x: (B, T, C) -> (B, C, T)
            x_p = x.permute(0, 2, 1)
            if self.pool_type == "max":
                x_p = F.max_pool1d(x_p, kernel_size=self.stride, stride=self.stride)
            else:
                x_p = F.avg_pool1d(x_p, kernel_size=self.stride, stride=self.stride)
            return x_p.permute(0, 2, 1)
        else:
            raise ValueError(f"TemporalPoolBlock expects 3D or 4D input, got {x.dim()}D")

@register("layers", "BodyPartPoolBlock")
class BodyPartPoolBlock(nn.Module):
    """
    Pools 86 nodes into 4 super nodes: Left Arm, Right Arm, Face, Torso.
    Input: (B, T, 86, C)
    Output: (B, T, 4, C)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        # mediapipe86 breakdown:
        left_arm = [0, 2, 4] + list(range(44, 65))
        right_arm = [1, 3, 5] + list(range(65, 86))
        face = list(range(8, 44))
        torso = [6, 7] # hips
        
        self.register_buffer("left_arm", torch.tensor(left_arm, dtype=torch.long))
        self.register_buffer("right_arm", torch.tensor(right_arm, dtype=torch.long))
        self.register_buffer("face", torch.tensor(face, dtype=torch.long))
        self.register_buffer("torso", torch.tensor(torso, dtype=torch.long))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, V, C)
        n0 = torch.mean(x[:, :, self.left_arm, :], dim=2, keepdim=True)
        n1 = torch.mean(x[:, :, self.right_arm, :], dim=2, keepdim=True)
        n2 = torch.mean(x[:, :, self.face, :], dim=2, keepdim=True)
        n3 = torch.mean(x[:, :, self.torso, :], dim=2, keepdim=True)
        
        return torch.cat([n0, n1, n2, n3], dim=2) # (B, T, 4, C)


@register("layers", "SelectNodesBlock")
class SelectNodesBlock(nn.Module):
    """
    Slices the topological graph strictly along specific node indices.
    Input: (B, T, V, C)
    Output: (B, T, V_subset, C)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        indices = config["indices"]
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, V, C)
        return x[:, :, self.indices, :]

@register("layers", "ParallelStreamsBlock")
class ParallelStreamsBlock(nn.Module):
    """
    Routes a tensor through multiple independent Sequential sub-networks simultaneously.
    Returns a Tuple of Tensors to be caught by a downstream ConcatBlock.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.streams_config = config.get("streams", [])
        self.streams = nn.ModuleList()
        self.stream_names = []
        
        # Lazy import to avoid circular dependency with registry
        from src.model.builder import ModelBuilder
        builder = ModelBuilder()
        
        # Use the injected input shape from the ModelBuilder if available,
        # otherwise fall back to a default dummy shape.
        injected_shape = config.get("_input_shape", None)
        if injected_shape is not None:
            sub_input_shape = injected_shape
        else:
            in_d = config.get("in_dim", 28)
            sub_input_shape = (1, 64, 86, in_d)
        
        for stream_conf in self.streams_config:
            self.stream_names.append(stream_conf["name"])
            sub_model = builder.build_model({"layers": stream_conf["layers"]}, sub_input_shape)
            self.streams.append(sub_model)
            
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        return tuple(stream(x) for stream in self.streams)

@register("layers", "ConcatBlock")
class ConcatBlock(nn.Module):
    """
    Catches a Tuple of Tensors produced by ParallelStreamsBlock and joins them.
    Input: Tuple[Tensor]
    Output: Tensor
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.dim = config.get("dim", -1)
        
    def forward(self, x: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        return torch.cat(x, dim=self.dim)

@register("layers", "LateScoreFusionBlock")
class LateScoreFusionBlock(nn.Module):
    """
    Accepts a tuple of independent logits from parallel streams and averages them.
    (B, T, C) or (B, C) -> mean across streams.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.reduction = config.get("reduction", "mean")

    def forward(self, stream_outputs: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        # stack outputs across a new dimension: (S, B, C) where S is number of streams
        stacked = torch.stack(stream_outputs, dim=0)
        
        if self.reduction == "mean":
            return torch.mean(stacked, dim=0)
        elif self.reduction == "sum":
            return torch.sum(stacked, dim=0)
        elif self.reduction == "max":
            return torch.max(stacked, dim=0)[0]
        else:
            raise ValueError(f"Unknown reduction type: {self.reduction}")

class DiagnosticTransformerDecoderLayer(nn.TransformerDecoderLayer):
    """
    A TransformerDecoderLayer that records the L2-norm of the delta added by each sub-block.
    This allows diagnosing 'Conditioning Collapse' by comparing the 'energy' of 
    Cross-Attention (Encoder signal) vs Self-Attention (Language Model signal).
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_norms = {
            "self_attn": 0.0,
            "cross_attn": 0.0,
            "ffn": 0.0
        }

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                tgt_is_causal=False, memory_is_causal=False):
        
        # We assume batch_first=True based on TransformerDecoderBlock config
        
        # 1. Self Attention Block
        x = tgt
        if self.norm_first:
            sa_out = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), 
                                   attn_mask=tgt_mask, 
                                   key_padding_mask=tgt_key_padding_mask,
                                   is_causal=tgt_is_causal)[0]
            x = x + self.dropout1(sa_out)
        else:
            sa_out = self.self_attn(x, x, x, 
                                   attn_mask=tgt_mask, 
                                   key_padding_mask=tgt_key_padding_mask,
                                   is_causal=tgt_is_causal)[0]
            x = self.norm1(x + self.dropout1(sa_out))
        norm_sa = torch.norm(x - tgt).item()

        # 2. Cross Attention Block (Encoder-Decoder)
        x_before_ca = x
        if self.norm_first:
            ca_out = self.multihead_attn(self.norm2(x), memory, memory, 
                                        attn_mask=memory_mask, 
                                        key_padding_mask=memory_key_padding_mask,
                                        is_causal=memory_is_causal)[0]
            x = x + self.dropout2(ca_out)
        else:
            ca_out = self.multihead_attn(x, memory, memory, 
                                        attn_mask=memory_mask, 
                                        key_padding_mask=memory_key_padding_mask,
                                        is_causal=memory_is_causal)[0]
            x = self.norm2(x + self.dropout2(ca_out))
        norm_ca = torch.norm(x - x_before_ca).item()

        # 3. Feed Forward Block
        x_before_ffn = x
        if self.norm_first:
            ffn_out = self.linear2(self.dropout(self.activation(self.linear1(self.norm3(x)))))
            x = x + self.dropout3(ffn_out)
        else:
            ffn_out = self.linear2(self.dropout(self.activation(self.linear1(x))))
            x = self.norm3(x + self.dropout3(ffn_out))
        norm_ffn = torch.norm(x - x_before_ffn).item()

        self.last_norms = {
            "self_attn": norm_sa,
            "cross_attn": norm_ca,
            "ffn": norm_ffn
        }
        return x

@register("layers", "TransformerDecoderBlock")
class TransformerDecoderBlock(nn.Module):
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        vocab_size = config["vocab_size"]
        embed_dim = config.get("embed_dim", 128)
        num_heads = config.get("num_heads", 4)
        num_layers = config.get("num_layers", 2)
        ff_dim = config.get("ff_dim", 512)
        dropout = config.get("dropout", 0.1)
        max_len = config.get("max_len", 100)
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # We reuse the existing PositionalEncoding inside this same file
        self.pos_encoder = PositionalEncoding(d_model=embed_dim, max_len=max_len)
        
        decoder_layer = DiagnosticTransformerDecoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=ff_dim, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
    def get_internal_norms(self):
        """Returns the average norms across all decoder layers."""
        norms = {"self_attn": 0.0, "cross_attn": 0.0, "ffn": 0.0}
        count = 0
        for layer in self.transformer_decoder.layers:
            if hasattr(layer, "last_norms"):
                for k in norms:
                    norms[k] += layer.last_norms[k]
                count += 1
        if count > 0:
            for k in norms:
                norms[k] /= count
        return norms
        
    def generate_square_subsequent_mask(self, sz, device):
        # Boolean Mask: True means masked out (future tokens).
        # Consistent with boolean padding masks to re-enable FlashAttention (PyTorch Fast Path).
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()
        return mask
        
    def forward(self, memory, tgt_tokens=None, tgt_padding_mask=None, memory_padding_mask=None):
        """
        memory: (B, T_enc, C) - the full unpooled temporal features from the encoder
        tgt_tokens: (B, T_tgt) - the target English token indices, pre-shifted for teacher forcing
        tgt_padding_mask: (B, T_tgt) - boolean tensor, True for padding positions
        memory_padding_mask: (B, T_enc) - boolean tensor, True for padding positions
        """
        import math
        
        # Safe fallback for ModelBuilder dry run which only passes memory
        if tgt_tokens is None:
            tgt_tokens = torch.zeros((memory.size(0), 1), dtype=torch.long, device=memory.device)
            
        B, T_tgt = tgt_tokens.size()
        
        # Create causal mask ensuring decoder cannot peak into the future
        tgt_causal_mask = self.generate_square_subsequent_mask(T_tgt, tgt_tokens.device)
        
        # Note PositionalEncoding scales by math.sqrt(d_model) internally
        tgt_emb = self.embedding(tgt_tokens)
        
        # PositionalEncoding in this file expects (B, T, D)
        tgt_emb = self.pos_encoder(tgt_emb) 
        
        # In case the encoder applied temporal pooling (e.g. TemporalPoolBlock), the memory sequence 
        # length will be smaller than the padding mask. We dynamically downsample the mask to match.
        if memory_padding_mask is not None and memory_padding_mask.size(1) != memory.size(1):
            import torch.nn.functional as F
            mask_float = memory_padding_mask.unsqueeze(1).float()
            mask_down = F.interpolate(mask_float, size=memory.size(1), mode='nearest')
            memory_padding_mask = mask_down.squeeze(1).bool()
        
        out = self.transformer_decoder(
             tgt=tgt_emb, 
             memory=memory, 
             tgt_mask=tgt_causal_mask,
             tgt_key_padding_mask=tgt_padding_mask,
             memory_key_padding_mask=memory_padding_mask
        )
        return out

@register("layers", "OutputLinearBlock")
class OutputLinearBlock(nn.Module):
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        in_features = config["in_features"]
        vocab_size = config["vocab_size"]
        self.linear = nn.Linear(in_features, vocab_size)
    
    def forward(self, x):
        return self.linear(x)

