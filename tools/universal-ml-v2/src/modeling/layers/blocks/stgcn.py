import torch
import torch.nn as nn
from src.modeling.layers.common.graph import GCNConv
from src.core.registry import register

@register("stgcn")
class STGCNBlock(nn.Module):
    """
    Spatio-Temporal Graph Convolutional Block.
    Structure:
    1. GCN (Spatial) + BN + ReLU
    2. TCN (Temporal) + BN
    3. Residual Connection + ReLU
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0.0, A=None, graph_layout=None):
        super().__init__()
        
        # Handle Graph Layout string -> Matrix
        if A is None and graph_layout is not None:
            if graph_layout == "mediapipe86":
                from src.modeling.layers.common.graph import MediaPipe86Graph
                graph = MediaPipe86Graph()
                A = graph.get_adjacency_matrix()
            else:
                raise ValueError(f"Unknown graph_layout: {graph_layout}")
        
        if A is None:
             raise ValueError("STGCNBlock requires either 'A' (matrix) or 'graph_layout' (string).")
             
        # 1. Spatial GCN
        # ST-GCN usually does (in -> out * something)? 
        # Here we assume GCN projects to out_channels first? Or keeps in_channels?
        # Standard: GCN(in -> out) -> TCN(out -> out)
        self.gcn = GCNConv(in_channels, out_channels, A)
        
        # 2. Temporal Conv (TCN)
        # Input (N, C, T, V). Conv2d on (T, V) dim? 
        # Kernel (Kt, 1).
        padding = ((kernel_size - 1) // 2, 0)
        
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(
                out_channels,
                out_channels,
                (kernel_size, 1),
                (stride, 1),
                padding,
            ),
            nn.BatchNorm2d(out_channels),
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

    def forward(self, x, A=None):
        """
        x: (N, C, T, V)
        """
        res = self.residual(x)
        
        # GCN
        x, _ = self.gcn(x, A)
        
        # TCN
        x = self.tcn(x)
        
        # Sum
        x = x + res
        x = self.relu(x)
        
        return x
