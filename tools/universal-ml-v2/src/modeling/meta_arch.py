import torch
import torch.nn as nn
from typing import List, Dict, Any
from src.core.registry import Registry

class SequentialMetaModel(nn.Module):
    """
    Constructs a sequential model from a list of config dicts.
    """
    def __init__(self, layers_config: List[Dict[str, Any]]):
        super().__init__()
        self.layers = nn.ModuleList()
        
        for layer_cfg in layers_config:
            # 1. Extract type
            t = layer_cfg.get("type")
            if not t:
                raise ValueError("Layer config must have a 'type' field.")
            
            # 2. Get class
            cls = Registry.get(t)
            
            # 3. Instantiate with kwargs
            # Remove 'type' from kwargs to avoid double argument error
            kwargs = {k: v for k, v in layer_cfg.items() if k != "type"}
            self.layers.append(cls(**kwargs))

    def forward(self, x: torch.Tensor, **kwargs):
        """
        Standard sequential forward.
        Ignores extra kwargs intended for other parts of the system.
        """
        out = x
        for layer in self.layers:
            out = layer(out)
        
        # MetaModel Contract: Return Dict
        return {"out": out}
