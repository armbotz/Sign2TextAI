import torch
import torch.nn as nn
from typing import Dict, Any, List
from src.core.registry import Registry
import importlib
import pkgutil
import sys
import os

def recursive_import(module_name):
    """Recursively import all submodules."""
    # Simplified: just import explicit paths we know for now
    # or walk path.
    # We'll hardcode imports for known 'src.modeling.layers' 
    # as dynamic walking is brittle in some envs.
    # Better: Ensure 'src.modeling' imports its children in __init__?
    # Or just iterate 'src/modeling/layers'
    
    base = "src.modeling.layers"
    try:
        importlib.import_module(f"{base}.common.graph")
        importlib.import_module(f"{base}.common.attention")
        importlib.import_module(f"{base}.blocks.stgcn")
        importlib.import_module(f"{base}.blocks.conformer")
        importlib.import_module(f"{base}.functional")
        importlib.import_module(f"{base}.combiners")
        importlib.import_module(f"{base}.atomic")
        importlib.import_module(f"{base}.common.embeddings")
    except ImportError as e:
        print(f"Builder Import Warning: {e}")

class SequentialMetaModel(nn.Module):
    def __init__(self, modules: List[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(modules)
        
    def forward(self, x, **kwargs):
        out = x
        for layer in self.layers:
            # Handle layers that accept kwargs (like Conformer mask)?
            # For now, simplistic forward
            if isinstance(out, tuple): # Some layers like GCN return (x, A)
                out = out[0]
                
            # If layer supports kwargs?
            # We assume most layers take just 'x' or handle ignores.
            # But GCNConv signature is (x, A=None).
            # Conformer is (x, mask=None).
            # We catch TypeError if needed, or inspect signature.
            # For speed, we just call layer(out).
            try:
                out = layer(out)
            except TypeError:
                out = layer(out) # Retry? No.
                # If layer expects more args, this crashes.
                # We assume correct pipeline design.
                raise
                
        # Contract: Dict output
        if isinstance(out, tuple):
            out = out[0]
        return {"out": out}

def build_model(config: Dict[str, Any], dummy_input: torch.Tensor = None) -> nn.Module:
    """
    Constructs model with Dry Run initialization.
    config: {'type': 'sequential', 'layers': [...]}
    dummy_input: (1, C, T, V) or similar.
    """
    recursive_import("src.modeling")
    
    model_type = config.get("type", "sequential")
    if model_type != "sequential":
        raise ValueError("Only 'sequential' model type supported in this Builder version.")
        
    layers_cfg = config.get("layers", [])
    
    # Context
    device = torch.device('cpu')
    if dummy_input is None:
        raise ValueError("Dummy input required for Dry Run.")
    
    current_input = dummy_input.to(device)
    
    modules = []
    
    with torch.no_grad():
        for i, cfg in enumerate(layers_cfg):
            l_type = cfg.get("type")
            kwargs = {k: v for k, v in cfg.items() if k != "type"}
            
            # Auto-Dim Resolution
            # Check kwarg values for "auto"
            resolved_kwargs = {}
            for k, v in kwargs.items():
                if v == "auto":
                    # Infer dim
                    # Usually 'in_channels' or 'd_model' or 'in_features'
                    # We assume dimension C is at index 1 for (N, C, T, V)
                    # or index 2 for (N, T, C).
                    # This is tricky.
                    # Heuristic:
                    # If rank=4 (N, C, T, V) -> C=1
                    # If rank=3 (N, T, C) -> C=2
                    # If rank=2 (N, C) -> C=1
                    ndim = current_input.ndim
                    if ndim == 4:
                        dim_val = current_input.shape[1]
                    elif ndim == 3:
                        dim_val = current_input.shape[2]
                    elif ndim == 2:
                        dim_val = current_input.shape[1]
                    else:
                        raise ValueError(f"Cannot infer auto dim for rank {ndim}")
                    
                    resolved_kwargs[k] = dim_val
                    resolved_kwargs[k] = dim_val
                elif isinstance(v, (list, tuple)) or hasattr(v, "__iter__") and not isinstance(v, str):
                    # Robust cast for omegaconf ListConfig -> tuple/list
                    # nn.Unflatten requires tuple
                    resolved_kwargs[k] = tuple(v)
                else:
                    resolved_kwargs[k] = v
            
            # Instantiate
            cls = Registry.get(l_type)
            layer = cls(**resolved_kwargs)
            
            # Dry Run Forward
            # GCNConv returns (x, A). Handle tuples.
            out = layer(current_input)
            if isinstance(out, tuple):
                current_input = out[0] 
            else:
                current_input = out
                
            modules.append(layer)
            print(f"[Builder] Layer {i} ({l_type}): Output Shape {current_input.shape}")
            
    return SequentialMetaModel(modules)
