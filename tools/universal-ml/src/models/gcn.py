import torch
import torch.nn as nn
import torch.nn.functional as F
from .pytorch import PyTorchAdapter

class GraphConv(nn.Module):
    """
    Spatial Graph Convolution as described in ST-GCN.
    """
    def __init__(self, in_channels, out_channels, adjacency, stride=1, dropout=0.0):
        super().__init__()
        self.adjacency = adjacency # (3, V, V) - 3 partitions (root, centripetal, centrifugal)
        self.num_subsets = adjacency.size(0)
        
        self.conv = nn.Conv2d(in_channels, out_channels * self.num_subsets, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        
        if stride != 1:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.down = lambda x: x
            
    def forward(self, x):
        """
        Input: (N, C, T, V)
        """
        N, C, T, V = x.size()
        A = self.adjacency.to(x.device)
        
        # Conv implementation: 
        # 1. Conv 1x1 to expand channels for each subset
        x_conv = self.conv(x) # (N, C_out*3, T, V)
        x_conv = x_conv.view(N, self.num_subsets, -1, T, V) # (N, 3, C_out, T, V)
        
        # 2. Multiply with Adjacency Matrix
        # (N, 3, C_out, T, V) * (3, V, V) -> Einstein Summation is easiest
        # x_conv: n k c t v
        # A: k v w (w is neighbor)
        # Result: n k c t w
        
        # Einsum is slow in some torch versions, use matmul
        out = torch.einsum('nkctv,kvw->nkctw', x_conv, A)
        
        # 3. Sum over subsets
        out = out.sum(dim=1) # (N, C_out, T, V)
        
        return out

class STGCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, adjacency, stride=1, dropout=0.0):
        super().__init__()
        
        # Temporal Conv: TCN (Kernel 9)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=(9, 1), padding=(4, 0), stride=(stride, 1)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True)
        )
        
        # Spatial Conv: GCN
        self.gcn = GraphConv(out_channels, out_channels, adjacency, dropout=dropout)
        
        # Residual
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = lambda x: x
            
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        # x: (N, C, T, V)
        res = self.residual(x)
        
        x = self.tcn(x)
        x = self.gcn(x)
        
        return self.relu(x + res)

class STGCN(nn.Module):
    """
    Spatial Temporal Graph Convolutional Network.
    Adapts flattened input (N, T, V*C) to (N, C, T, V) and back.
    """
    def __init__(self, num_classes, input_dim=602, hidden_dim=64, num_layers=9, dropout=0.2, **kwargs):
        super().__init__()
        
        # Check for unused kwargs (Strict Config)
        if kwargs:
            raise TypeError(f"STGCN received unexpected arguments: {list(kwargs.keys())}")
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.dropout_p = dropout
        
        # Graph Params
        # We need to know V (vertices) and C (channels per vertex)
        # Default for our full pipeline: 86 landmarks, 7 channels = 602
        if self.input_dim % 86 == 0:
            self.V = 86
            self.C = self.input_dim // 86
        elif self.input_dim % 75 == 0:
            self.V = 75
            self.C = self.input_dim // 75
        else:
             # Fallback
             self.V = 86
             self.C = self.input_dim // 86
             
        # Adjacency Matrix
        self.A = self._get_adjacency_matrix(self.V)
        
        # Network
        # We support dynamic depth if num_layers is changed, though STGCN topology is usually fixed.
        # Standard STGCN is 9 layers. If user requests 4, we slice it? 
        # Or we generate a pattern. Let's make it simple: 
        # Repeat the block (1, 1, 1, 2, 2, 2...) pattern based on num_layers.
        
        # Standard: [1, 1, 1, 2, 2, 2, 4, 4, 4] (9 layers)
        # If num_layers=3 -> [1, 2, 4] ?
        # Let's trust the user config if they provide a custom list, otherwise default to standard.
        
        # For now, let's keep the standard hardcoded pattern but scale channels by hidden_dim.
        # hidden_dim effectively becomes 'base_channels'
        
        # Logic: If hidden_dim=64, we get 64, 128, 256.
        # If hidden_dim=32, we get 32, 64, 128.
        
        layers = [1, 1, 1, 2, 2, 2, 4, 4, 4] 
        # If user requests fewer layers, we truncate?
        if num_layers != 9:
             # Basic adaptation: Just repeat 1 until num_layers
             # This is a bit naive for GCN. 
             # Let's error if strictly not 9 for now, OR implement a generation logic.
             # User asked for "smaller architectures".
             # If num_layers = 3, we can do [1, 2, 4].
             if num_layers < 9:
                 pass # Logic needed here
        
        # Re-implementing simplified layer generation for variable depth
        # Cycle through 1, 2, 4 multipliers
        layers = []
        multiplier = 1
        for i in range(num_layers):
            if i > 0 and i % 3 == 0: multiplier *= 2
            layers.append(multiplier)
            
        base_channels = hidden_dim
        
        self.data_bn = nn.BatchNorm1d(self.input_dim)
        
        self.st_gcn_networks = nn.ModuleList()
        in_c = self.C
        
        for i, m in enumerate(layers):
            # Downsample stride logic matches multiplier increase (roughly)
            stride = 1 
            if i > 0 and layers[i] > layers[i-1]:
                stride = 2 # standard GCN downsizes when channel doubles
            
            # Correction: Original ST-GCN strides at 4th and 7th layer (indices 3, 6)
            # which corresponds to the start of the 2x and 4x blocks.
            
            out_c = base_channels * m
            self.st_gcn_networks.append(STGCNBlock(in_c, out_c, self.A, stride, self.dropout_p))
            in_c = out_c
            
        self.fc = nn.Linear(in_c, self.num_classes)

    def forward(self, x, lengths=None):
        # x: (N, T, V*C)
        N, T, Dim = x.size()
        
        # Data BN
        x = x.permute(0, 2, 1) # (N, Dim, T)
        x = self.data_bn(x)
        x = x.permute(0, 2, 1) # (N, T, Dim)
        
        # Reshape to (N, C, T, V)
        x = x.view(N, T, self.V, self.C) # (N, T, V, C)
        x = x.permute(0, 3, 1, 2).contiguous() # (N, C, T, V)
        
        # Forward GCN
        for layer in self.st_gcn_networks:
            x = layer(x)
            
        # Global Pooling (N, C, T, V) -> (N, T, C)
        # Pool over V (average all nodes), Keep T
        x = x.mean(dim=3) # (N, C, T)
        x = x.permute(0, 2, 1) # (N, T, C)
        
        # x = F.avg_pool2d(x, x.size()[2:]) # (N, C, 1, 1)
        # x = x.view(N, -1)
        
        out = self.fc(x)
        return out

    def _get_adjacency_matrix(self, num_nodes):
        """
        Creates the skeletal graph adjacency matrix.
        Nodes: 86
        - 0-7: Pose (Shoulders, Elbows, Wrists, Hips)
        - 8-43: Face (Brows, Eyes, Lips, Oval)
        - 44-64: Left Hand
        - 65-85: Right Hand
        """
        edges = []
        
        # --- 1. POSE (0-7) ---
        # 0: L.Sh, 1: R.Sh, 2: L.Elb, 3: R.Elb, 4: L.Wri, 5: R.Wri, 6: L.Hip, 7: R.Hip
        pose_edges = [
            (0, 1), (0, 2), (2, 4), (1, 3), (3, 5), # Arms & Shoulders
            (0, 6), (1, 7), (6, 7)                  # Torso
        ]
        edges.extend(pose_edges)
        
        # --- 2. HANDS (44-85) ---
        # Left Hand (44-64), Right Hand (65-85)
        # Wrist indices: 44 (LH), 65 (RH)
        # Connect to Pose Wrists: 4 (L) -> 44 (L), 5 (R) -> 65 (R)
        edges.append((4, 44))
        edges.append((5, 65))
        
        for start_idx in [44, 65]:
            # Fingers: 5 chains of 4 points + wrist
            # Thumb: 0-1-2-3-4 (Relative)
            # Index: 0-5-6-7-8
            # ...
            # Global Indices = start_idx + relative
            
            # Bases connected to Wrist (0)
            for finger_base in [1, 5, 9, 13, 17]:
                edges.append((start_idx, start_idx + finger_base))
                
            # Finger Segments
            for finger_start in [1, 5, 9, 13, 17]:
                for i in range(3):
                    cur = start_idx + finger_start + i
                    edges.append((cur, cur + 1))
                    
        # --- 3. FACE (8-43) ---
        # Anchor: Index 40 (Chin) -> Pose 0, 1
        edges.append((40, 0))
        edges.append((40, 1))
        
        # Face Internal (Simplified Contours)
        # Brows: 8-12 (L), 13-17 (R) - Linear chains
        for i in range(8, 12): edges.append((i, i+1))
        for i in range(13, 17): edges.append((i, i+1))
        
        # Eyes: 18-21 (L), 22-25 (R) - Loops
        # 18-19-20-21-18
        pose_eyes_l = [18, 19, 20, 21]; pose_eyes_r = [22, 23, 24, 25]
        for loop in [pose_eyes_l, pose_eyes_r]:
            for i in range(len(loop)):
                edges.append((loop[i], loop[(i+1)%len(loop)]))
                
        # Lips: 26-39 (14 points)
        # Outer Loop / Inner Loop mix. Let's just chain them for flow.
        for i in range(26, 39): edges.append((i, i+1))
        edges.append((39, 26)) # Close loop
        
        # Oval (Chin etc): 40-43
        # Connect to Face Center/Lips? 
        # Connect 40 (Chin) to Lips bottom (35?)
        edges.append((40, 35)) 
        
        # --- BUILD ADJACENCY ---
        A = torch.zeros(num_nodes, num_nodes)
        
        # Self-loops
        for i in range(num_nodes):
            A[i, i] = 1
            
        # Edges
        for i, j in edges:
            A[i, j] = 1
            A[j, i] = 1
            
        # Normalize: D^-0.5 A D^-0.5
        D = A.sum(dim=1)
        D_inv_sqrt = torch.pow(D, -0.5)
        D_inv_sqrt[D_inv_sqrt == float('inf')] = 0
        D_mat = torch.diag(D_inv_sqrt)
        
        A_norm = torch.mm(torch.mm(D_mat, A), D_mat)
        
        # Uniform Strategy: Stack 3 times
        A_stack = torch.stack([A_norm, A_norm, A_norm], dim=0)
        
        return A_stack.float()

class STGCNAdapter(PyTorchAdapter):
    def _init_model(self, config):
        return STGCN(config)
