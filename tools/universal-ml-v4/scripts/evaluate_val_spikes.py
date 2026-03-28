import torch
import pyarrow as pa
import numpy as np
import os
from src.core.config import load_config
from src.engine.runners.deep_learning import DeepLearningRunner
from src.data.adapters.runtime import RuntimeDataAdapter
from src.core.registry import get as get_from_registry
import logging
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO)

def main():
    config = load_config("config/asl_signnet_v19a_ctr_conformer_invariant.yaml")
    
    # Load model architecture
    from src.model.builder import ModelBuilder
    model = ModelBuilder(config.model).build()
    
    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval() # Evolve into spiking mode
    
    # Isolate feature engineering blocks from the built model
    feature_blocks = model.feature_engineering
    
    # Create random batch of size 256
    kp = torch.randn(256, 64, 86, 7).to(device)
    
    with torch.no_grad():
        for i, block in enumerate(feature_blocks):
            kp = block(kp)
            print(f"Block {type(block).__name__} Output Min/Max: {kp.min().item():.2f} / {kp.max().item():.2f}")
            if torch.isnan(kp).any() or torch.isinf(kp).any():
                print(f"!!! CRITICAL FAILURE in block {type(block).__name__}: NaN or Inf found in features !!!")
                return
            
            # Check for extreme values
            max_val = kp.abs().max().item()
            if max_val > 1000:
                print(f"!!! CRITICAL FAILURE in block {type(block).__name__}: Extreme value {max_val} found !!!")
                return
                
        # Forward pass through layers
        for layer in model.layers:
            kp = layer(kp)
            if torch.isnan(kp).any() or torch.isinf(kp).any():
                print(f"!!! CRITICAL FAILURE in layer {type(layer).__name__}: NaN or Inf found !!!")
                return
            max_val = kp.abs().max().item()
            if max_val > 1000:
                print(f"!!! CRITICAL FAILURE in layer {type(layer).__name__}: Extreme value {max_val} found !!!")
                return
                
    print(f"Scan complete. Architecture is numerically stable for random inputs.")

if __name__ == "__main__":
    main()
