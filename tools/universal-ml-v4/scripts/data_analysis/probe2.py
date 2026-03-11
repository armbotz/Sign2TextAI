from src.core.config import load_config
import logging
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("probe")

config = load_config("config/asl_signnet_v14.yaml")

print("Original [0] in_dim:", getattr(config.model.layers[0], "in_dim", None))

feature_configs = getattr(config.data, "feature_engineering", []) 
arrow_dir = getattr(config.data, "arrow_output_dir", "data/training_ready/asl_citizen_arrow") 

try:
    meta_path = Path(arrow_dir) / "features_metadata.json"
    if meta_path.exists():
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        layout = meta.get("channel_layout", {})
        indices = []
        if "base" in layout:
            indices.extend(list(range(layout["base"][0], layout["base"][1])))
            
        for blk in feature_configs:
            btype = getattr(blk, "type", "")
            if btype in layout:
                indices.extend(list(range(layout[btype][0], layout[btype][1])))
                
        in_dim = len(set(indices))
        print("Calculated in_dim:", in_dim)
        
        def inject_in_dim(layers, expected_old_dim):
            for layer in layers:
                layer_type = getattr(layer, "type", "")
                if layer_type in ["FeatureNormalizationBlock", "LinearBlock"]:
                    current_in_dim = getattr(layer, "in_dim", None)
                    print(f"Layer {layer_type} has in_dim: {current_in_dim}")
                    if current_in_dim == expected_old_dim:
                        setattr(layer, "in_dim", in_dim)
                        print(f"-> Injected {in_dim} to {layer_type}!")
                elif layer_type == "ParallelStreamsBlock":
                    streams = getattr(layer, "streams", [])
                    print(f"Recursing into streams: {len(streams)}")
                    for stream in streams:
                        stream_layers = getattr(stream, "layers", [])
                        inject_in_dim(stream_layers, expected_old_dim)

        inject_in_dim(config.model.layers, 28)
        
        print("After injection [0] in_dim:", getattr(config.model.layers[0], "in_dim", None))
        
except Exception as e:
    import traceback
    traceback.print_exc()
