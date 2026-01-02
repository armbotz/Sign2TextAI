import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from typing import Dict, Any
from ..core.registry import get, import_all_modules
from .meta_arch import GraphMetaModel

def build_model(config: DictConfig, dummy_input: Dict[str, torch.Tensor]) -> nn.Module:
    """
    Constructs the model by running a dummy input through it layer by layer.
    """
    # 1. Auto-discover components
    import_all_modules("src.modeling.layers")
    
    model_type = config.model.type
    if model_type != "graph":
        # Direct component build (e.g. Clustering)
        return get(config.model.type)(**config.model.get("params", {}))

    # Graph construction
    layer_configs = config.model.layers
    layers = nn.ModuleList()
    
    # Clone dummy input for dry run state
    # Ensure it's on CPU
    state = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in dummy_input.items()}
    
    print("\n[Builder] Starting Dry Run Initialization...")
    
    with torch.no_grad():
        for i, layer_conf in enumerate(layer_configs):
            name = layer_conf["name"]
            type_name = layer_conf["type"]
            params = OmegaConf.to_container(layer_conf.get("params", OmegaConf.create({})), resolve=True)
            inputs = layer_conf.get("inputs", [])
            
            # Resolve Inputs from State
            layer_inputs = []
            for inp_name in inputs:
                if inp_name not in state:
                    raise ValueError(f"Layer '{name}' needs '{inp_name}', but not found in state.")
                layer_inputs.append(state[inp_name])
            
            # Auto-dimension resolution
            if params.get("input_dim") == "auto":
                # Infer from first input
                # Heuristic: tensor.shape[1] is channel/dim usually?
                # or shape[-1]?
                # Depends on tensor content (B, C, T) vs (B, T, D).
                # We need a robust convention. v2 assumes standard tensors.
                # Let's assume standard Linear/Transformer (B, ..., D) -> shape[-1]
                # OR (B, C, ...) -> shape[1]
                
                # Check previous layer type or tensor input?
                # Simplest: Just grab the last dim of the first input tensor.
                # Most layers in this library (Linear, Conformer) work on last dim.
                # Only Conv2d/GraphConv work on dim 1.
                # NOTE: This creates ambiguity.
                # Fix: User specified conventions. BUT for now, let's look at the shape.
                # If 3 dims (B, T, D), assume D is last.
                # If 4 dims (B, C, V, T), assume C is dim 1.
                
                input_tensor = layer_inputs[0]
                if input_tensor.ndim == 4:
                    params["in_channels"] = input_tensor.shape[1] # Conv style
                    del params["input_dim"]
                else:
                    params["input_dim"] = input_tensor.shape[-1] # Linear style
                    
                print(f"  > Resolved {name}.input_dim = {params.get('input_dim', params.get('in_channels'))}")

            # Instantiate
            cls = get(type_name)
            layer = cls(**params)
            
            # Dry Run Forward
            if len(layer_inputs) == 1:
                out = layer(layer_inputs[0])
            else:
                out = layer(layer_inputs)
            
            state[name] = out
            layers.append(layer)

    return GraphMetaModel(layers, layer_configs)
