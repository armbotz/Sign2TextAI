import torch
import yaml
from src.model.builder import ModelBuilder

def diagnose_model_io(config_path):
    print(f"Loading config: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # input_shape from config
    input_shape = config['data']['input_shape']
    # If input_shape is [null, 64, 86, 28], we use [1, 64, 86, 28] for dry run
    concrete_shape = [s if s is not None else 1 for s in input_shape]
    
    builder = ModelBuilder()
    model = builder.build_model(config['model'], input_shape)
    
    # Check the first few layers
    print("\nLayer-by-Layer Output Shapes:")
    current_input = torch.zeros(concrete_shape)
    for i, layer in enumerate(model):
        prev_shape = current_input.shape
        current_input = layer(current_input)
        print(f"  Layer {i} ({type(layer).__name__}): {prev_shape} -> {current_input.shape}")
        
    print(f"\nFinal Input to Task Head: {current_input.shape}")

if __name__ == "__main__":
    import sys
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config/asl_signnet_v19a_ctr_conformer_invariant.yaml"
    diagnose_model_io(config_file)
