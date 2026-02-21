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
        
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim) if config.get("use_bn", True) else nn.Identity(),
            nn.ReLU() if config.get("activation", "relu") == "relu" else nn.Identity(),
            nn.Dropout(config.get("dropout", 0.0))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, T, V, C) or (B, D)
        """
        if x.dim() == 4:
            B, T, V, C = x.shape
            x = x.view(B * T * V, C)
            x = self.net(x)
            return x.view(B, T, V, -1)
        return self.net(x)

@register("layers", "STGCNBlock")
class STGCNBlock(nn.Module):
    """
    Skeletal spatio-temporal convolution block.
    Placeholder for actual ST-GCN implementation.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.in_channels = config["in_dim"]
        self.out_channels = config["out_dim"]
        
        # Temporal convolution
        self.tcn = nn.Conv2d(self.in_channels, self.out_channels, (9, 1), padding=(4, 0))
        self.bn = nn.BatchNorm2d(self.out_channels)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input format: (Batch, Time, Nodes, Channels)
        ST-GCN expects: (Batch, Channels, Time, Nodes)
        """
        x = x.permute(0, 3, 1, 2)
        x = self.tcn(x)
        x = self.bn(x)
        x = self.relu(x)
        return x.permute(0, 2, 3, 1)


@register("layers", "GlobalPoolBlock")
class GlobalPoolBlock(nn.Module):
    """
    Reduces spatial/temporal dimensions via global pooling.

    Transforms [B, T, V, C] → [B, C] so the classification head
    only projects a C-dim vector to num_classes, avoiding a massive
    [B, T, V, num_classes] intermediate tensor.

    Config options:
        mode: "mean" (default), "max", or "flatten"
        dims: list of dims to pool (default: [1, 2] for T and V)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.mode = config.get("mode", "mean")
        self.dims = config.get("dims", [1, 2])  # Pool T and V by default

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:  (B, T, V, C) or (B, T, C) or any shape
        Output: (B, C) after pooling over specified dims
        """
        if self.mode == "mean":
            return torch.mean(x, dim=self.dims)
        elif self.mode == "max":
            # Pool sequentially for multi-dim max
            result = x
            for d in sorted(self.dims, reverse=True):
                result = torch.max(result, dim=d).values
            return result
        elif self.mode == "flatten":
            # Flatten all pooled dims into one and keep batch
            return x.flatten(start_dim=1)
        else:
            raise ValueError(f"Unknown pool mode: {self.mode}. Use 'mean', 'max', or 'flatten'.")
