from src.core.config import load_config
import logging
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("probe")

config = load_config("config/asl_signnet_v14.yaml")

print("Loaded config")
print("Features:", config.data.get("feature_engineering", []))

feature_configs = getattr(config.data, "feature_engineering", []) if getattr(config, "data", None) else []
arrow_dir = getattr(config.data, "arrow_output_dir", "data/training_ready/asl_citizen_arrow") if getattr(config, "data", None) else "data/training_ready/asl_citizen_arrow"

try:
    meta_path = Path(arrow_dir) / "features_metadata.json"
    if meta_path.exists():
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        layout = meta.get("channel_layout", {})
        indices = []
        if "base" in layout:
            start, end = layout["base"]
            indices.extend(list(range(start, end)))
            
        for blk in feature_configs:
            btype = blk.get("type") if hasattr(blk, "get") else getattr(blk, "type", "")
            if btype in layout:
                start, end = layout[btype]
                indices.extend(list(range(start, end)))
                
        in_dim = len(set(indices))
        logger.info(f"Dynamic Feature Slicing: Active Input Dimension = {in_dim}")
        
        if getattr(config.data, "input_shape", None) and isinstance(config.data.input_shape, list):
            config.data.input_shape[-1] = in_dim
            
        def inject_in_dim(layers, expected_old_dim):
            print("inject_in_dim called")
            for layer in layers:
                layer_type = layer.get("type") if hasattr(layer, "get") else getattr(layer, "type", "")
                if layer_type in ["FeatureNormalizationBlock", "LinearBlock"]:
                    current_in_dim = layer.get("in_dim") if hasattr(layer, "get") else getattr(layer, "in_dim", None)
                    print(f"Layer {layer_type} has in_dim {current_in_dim}, expected {expected_old_dim}")
                    if current_in_dim == expected_old_dim:
                        if hasattr(layer, "__setitem__"):
                            layer["in_dim"] = in_dim
                        else:
                            setattr(layer, "in_dim", in_dim)
                        print(f"Injected in_dim={in_dim} into {layer_type}")
                elif layer_type == "ParallelStreamsBlock":
                    streams = layer.get("streams", []) if hasattr(layer, "get") else getattr(layer, "streams", [])
                    for stream in streams:
                        stream_layers = stream.get("layers", []) if hasattr(stream, "get") else getattr(stream, "layers", [])
                        inject_in_dim(stream_layers, expected_old_dim)

        inject_in_dim(config.model.layers, meta.get("total_channels", 28))
    else:
        print("Meta path does not exist")
except Exception as e:
    logger.warning(f"Failed to calculate dynamic in_dim: {e}")
    import traceback
    traceback.print_exc()

print("Final in_dim check:")
print("FeatureNormalizationBlock:", config.model.layers[0].get("in_dim"))
