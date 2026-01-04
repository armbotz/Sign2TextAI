import torch.nn as nn
from src.core.registry import register

@register("linear")
class LinearAdapter(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias=bias)

@register("relu")
class ReLUAdapter(nn.ReLU):
    def __init__(self, inplace=False):
        super().__init__(inplace=inplace)

@register("dropout")
class DropoutAdapter(nn.Dropout):
    def __init__(self, p=0.5, inplace=False):
        super().__init__(p=p, inplace=inplace)

@register("flatten")
class FlattenAdapter(nn.Flatten):
    def __init__(self, start_dim=1, end_dim=-1):
        super().__init__(start_dim=start_dim, end_dim=end_dim)
