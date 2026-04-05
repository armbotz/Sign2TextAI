import os
import sys
import time
import torch
import torch.nn as nn
import numpy as np

# Add project root to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.model.layers.blocks import PoseInvarianceBlock

def benchmark_block(B=2048, T=64, V=86, C=7, iterations=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmarking on device: {device}")
    print(f"Batch Size: {B}, Sequence Length: {T}, Nodes: {V}, Channels: {C}")
    
    # Dummy data
    x = torch.randn((B, T, V, C), device=device)
    
    # Initialize Block
    config = {
        "l_shoulder_idx": 0,
        "r_shoulder_idx": 1,
        "scale_target": 1.0,
        "robust_scaling": True
    }
    block = PoseInvarianceBlock(config).to(device)
    block.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(5):
            _ = block(x)
            
    # Measure Latency
    torch.cuda.synchronize() if device.type == "cuda" else None
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(iterations):
            _ = block(x)
            
    torch.cuda.synchronize() if device.type == "cuda" else None
    end_time = time.time()
    
    avg_latency = (end_time - start_time) / iterations
    throughput = (B * iterations) / (end_time - start_time)
    
    print(f"\n--- Results ---")
    print(f"Average Latency (Batch of {B}): {avg_latency*1000:.4f} ms")
    print(f"Throughput: {throughput:.2f} items/sec")
    
    # Estimate epoch impact
    # ASL Citizen has ~83,000 samples for training
    NUM_SAMPLES = 83000
    estimated_overhead = (NUM_SAMPLES / B) * avg_latency
    print(f"Estimated overhead per epoch (83k samples): {estimated_overhead:.4f} seconds")

if __name__ == "__main__":
    # Test with a realistic batch size (e.g. 256 or 512)
    # The user mentioned a batch size of 256 in the config.
    benchmark_block(B=256, T=64, V=86, C=7)
