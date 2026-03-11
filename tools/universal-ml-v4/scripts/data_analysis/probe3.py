from src.core.config import load_config
import logging
import json
from pathlib import Path

config = load_config("config/asl_signnet_v14.yaml")

print("Original [0] in_dim:", config.model.layers[0].get("in_dim", None))

def inject_in_dim(layers, expected_old_dim, in_dim):
    for idx, layer in enumerate(layers):
        layer_type = layer.get("type", "")
        if layer_type in ["FeatureNormalizationBlock", "LinearBlock"]:
            current_in_dim = layer.get("in_dim", None)
            print(f"Layer {layer_type} has in_dim: {current_in_dim}")
            if current_in_dim == expected_old_dim:
                # Try modifying the dict directly
                layer["in_dim"] = in_dim
                print(f"-> Set layer['in_dim'] = {in_dim}")
        elif layer_type == "ParallelStreamsBlock":
            streams = layer.get("streams", [])
            for stream in streams:
                stream_layers = stream.get("layers", [])
                inject_in_dim(stream_layers, expected_old_dim, in_dim)

inject_in_dim(config.model.layers, 28, 16)
print("After injection [0] in_dim:", config.model.layers[0].get("in_dim", None))

# Try deep copy or full replacement?
layer0 = config.model.layers[0]
layer0["in_dim"] = 16
config.model.layers[0] = layer0
print("After manual replace [0] in_dim:", config.model.layers[0].get("in_dim", None))
