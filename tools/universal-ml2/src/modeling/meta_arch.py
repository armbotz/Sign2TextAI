import torch
import torch.nn as nn
from typing import Dict, List, Any

class GraphMetaModel(nn.Module):
    """
    Executes a list of layers as a Directed Acyclic Graph.
    State is maintained in a dictionary.
    """
    def __init__(self, layers: nn.ModuleList, layer_configs: List[Dict[str, Any]]):
        super().__init__()
        self.layers = layers
        self.layer_configs = layer_configs

    def forward(self, x: Dict[str, torch.Tensor] = None, **kwargs) -> Dict[str, torch.Tensor]:
        """
        x: Input dictionary (e.g., {"inputs": tensor, "lengths": tensor})
        kwargs: Additional arguments (used if inputs are unpacked)
        """
        # Robust Input Handling
        # If model is called as model(**inputs), x is passed as first arg 'inputs' or 'x'.
        # If 'x' is in kwargs, or called with keyword args, we reconstruct the state.
        
        if x is None:
             state = kwargs
        elif isinstance(x, dict):
             state = x.copy()
             state.update(kwargs)
        else:
             # x is a Tensor (likely the primary input)
             # We assume it maps to 'x' or use generic name?
             # Based on call convention, if unpacked, x corresponds to the first argument name.
             state = {"x": x}
             state.update(kwargs)
        
        for layer, config in zip(self.layers, self.layer_configs):
            name = config["name"]
            inputs = config.get("inputs", [])
            
            # Resolve Inputs
            # Case 1: No inputs specified -> Use previous layer output (sequential behavior) - NOT Supported safely here without order.
            # Case 2: Explicit inputs
            
            layer_inputs = []
            for inp_name in inputs:
                if inp_name not in state:
                    raise KeyError(f"Layer '{name}' requested missing input '{inp_name}'. Available: {state.keys()}")
                layer_inputs.append(state[inp_name])
            
            # Pass to layer
            # If 1 input, unpack. If >1, pass list (for Combiners).
            if len(layer_inputs) == 1:
                out = layer(layer_inputs[0])
            else:
                out = layer(layer_inputs)
                
            state[name] = out
            
        return state
