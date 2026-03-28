import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple, Optional, Union
from src.core.registry import get as get_from_registry
import logging
import copy
import re

# Ensure layers are registered
import src.model.layers.blocks

logger = logging.getLogger(__name__)

class ModelBuilder:
    """
    Constructs PyTorch models from configuration. 
    Performs 'Dry Runs' to resolve 'auto' dimensions.
    """
    def __init__(self):
        pass

    def build_model(self, config: Dict[str, Any], input_shape: Tuple[int, ...]) -> nn.Module:
        """
        config: {
            'layers': [
                {'type': 'LinearBlock', 'in_dim': 'auto', 'out_dim': 128},
                ...
            ],
            'load_weights_from': 'path/to/ckpt',
            'freeze': ['layer_name_pattern']
        }
        """
        # 1. Chain Feature Engineering (GPU) and Main Layers
        feature_configs = config.get("feature_engineering", [])
        architecture_configs = config.get("layers", [])
        
        # Combine into a unified sequence for building
        full_config_sequence = feature_configs + architecture_configs
        model_layers = []
        
        # We use a dummy tensor to track shapes (replace None/null dims with 1)
        concrete_shape = [s if s is not None else 1 for s in input_shape]
        dummy_input = torch.zeros(concrete_shape)
        current_input = dummy_input
        
        for i, layer_conf in enumerate(full_config_sequence):
            resolved_conf = copy.deepcopy(layer_conf)
            layer_type = resolved_conf.pop("type")
            
            # Resolve 'auto' dimensions
            if resolved_conf.get("in_dim") == "auto":
                resolved_conf["in_dim"] = current_input.shape[-1]
            
            # Inject the current tracked shape for blocks that build sub-models
            # (e.g., ParallelStreamsBlock needs to know the true input shape)
            if torch.is_tensor(current_input):
                resolved_conf["_input_shape"] = tuple(current_input.shape)
            
            # Instantiate layer
            layer_class = get_from_registry("layers", layer_type)
            layer_instance = layer_class(resolved_conf)
            
            # Dry run
            layer_instance.eval()
            
            def get_shape(x):
                return x.shape if torch.is_tensor(x) else tuple(getattr(t, "shape", "?") for t in x)
            
            prev_shape = get_shape(current_input)
            current_input = layer_instance(current_input)
            
            model_layers.append(layer_instance)
            logger.info(f"Layer {i} ({layer_type}): {prev_shape} -> {get_shape(current_input)}")

        model = nn.Sequential(*model_layers)
        
        if config.get("load_weights_from"):
            self._load_partial_weights(
                model, 
                config["load_weights_from"], 
                config.get("exclude_layers", [])
            )
            
        if config.get("freeze"):
            self._freeze_layers(model, config["freeze"])
            
        return model

    def _load_partial_weights(self, model: nn.Module, path: str, exclude: List[str]):
        checkpoint = torch.load(path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        
        filtered_dict = {}
        for k, v in state_dict.items():
            if any(re.search(p, k) for p in exclude):
                continue
            filtered_dict[k] = v
            
        model.load_state_dict(filtered_dict, strict=False)
        logger.info(f"Loaded weights from {path} (Excluded: {exclude})")

    def _freeze_layers(self, model: nn.Module, patterns: List[str]):
        for name, param in model.named_parameters():
            # Use regex for more precise freezing (e.g. ^0\. to match only first layer)
            if any(re.search(p, name) for p in patterns):
                param.requires_grad = False
                logger.info(f"Froze parameter: {name}")
