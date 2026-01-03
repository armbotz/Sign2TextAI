import torch
import torch.nn as nn
from ..common.graph import GraphConv
from src.core.registry import register

@register("stgcn_block")
class STGCNBlock(nn.Module):
    """
    Spatio-Temporal GCN Block.
    Structure: GCN -> BN -> ReLU -> TemporalConv -> BN -> ReLU -> Residual
    """
    def __init__(self, in_channels, out_channels, kernel_size=(3, 9), stride=1, dropout=0.0):
        # kernel_size[0] -> K partitions (Graph)
        # kernel_size[1] -> Temporal Kernel
        super().__init__()
        self.gcn = GraphConv(in_channels, out_channels, kernel_size[0])
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(
                out_channels, 
                out_channels, 
                (1, kernel_size[1]), 
                (1, stride),
                padding=(0, (kernel_size[1]-1)//2)
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout)
        )
        
        # Residual connection
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(
                    in_channels, 
                    out_channels, 
                    (1, 1), 
                    (1, stride)
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Identity()
            
        self.relu = nn.ReLU()

    def forward(self, x, A):
        """
        x: (N, C, V, T)
        A: (K, V, V)
        """
        res = self.residual(x)
        
        x = self.gcn(x, A)
        x = self.tcn(x)
        
        return self.relu(x + res)
