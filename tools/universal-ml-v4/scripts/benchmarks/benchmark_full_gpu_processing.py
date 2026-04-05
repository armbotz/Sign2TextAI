import os
import sys
import time
import torch
import torch.nn as nn
import numpy as np

# Add project root to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.model.layers.blocks import (
    PoseInvarianceBlock, KinematicsBlock, BoneFeatureBlock,
    RelativeCoordinatesBlock, InteractionFeatureBlock,
    HandAnglesBlock, PinchDistancesBlock, EnergyFeatureBlock,
    FeatureNormalizationBlock
)

def benchmark_full_pipeline(B=256, T=64, V=86, C=7, iterations=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmarking FULL GPU PIPELINE on device: {device}")
    print(f"Batch Size: {B}, Sequence Length: {T}, Nodes: {V}, Channels (In): {C}")
    
    # 1. Setup Data
    x = torch.randn((B, T, V, C), device=device)
    
    # 2. Setup Blocks (Chain)
    blocks = []
    
    # Pose Invariance (Centering/Rotation/Scaling)
    blocks.append(PoseInvarianceBlock({
        "l_shoulder_idx": 0, "r_shoulder_idx": 1, "scale_target": 1.0, "robust_scaling": True
    }))
    
    # Kinematics (+6: accel, jerk)
    blocks.append(KinematicsBlock({}))
    
    # Bone Features (+3)
    blocks.append(BoneFeatureBlock({
        "graph_layout": "mediapipe86", "graph_strategy": "spatial"
    }))
    
    # Relative Coordinates (+3)
    blocks.append(RelativeCoordinatesBlock({
        "mappings": [
            {"anchor": 4, "targets": list(range(44, 65))},
            {"anchor": 5, "targets": list(range(65, 86))},
            {"anchor": 40, "targets": list(range(8, 44))}
        ]
    }))
    
    # Interactions (+9: 3 pairs * 3 dims)
    blocks.append(InteractionFeatureBlock({
        "interactions": [
            {"source": 4, "target": 5},
            {"source": 4, "target": 40},
            {"source": 5, "target": 40}
        ]
    }))
    
    # Hand Angles (+18)
    blocks.append(HandAnglesBlock({}))
    
    # Pinch Distances (+8)
    blocks.append(PinchDistancesBlock({}))
    
    # Energy (+2)
    blocks.append(EnergyFeatureBlock({}))
    
    # Move all to device
    for b in blocks:
        b.to(device)
        b.eval()
        
    # Create the sequence
    pipeline = nn.Sequential(*blocks)
    
    # 3. Dry Run to check final channel count
    with torch.no_grad():
        y = pipeline(x)
        print(f"Output Channels: {y.shape[-1]} (added {y.shape[-1] - C} features)")
        
    # 4. Benchmarking
    torch.cuda.synchronize() if device.type == "cuda" else None
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(iterations):
            _ = pipeline(x)
            
    torch.cuda.synchronize() if device.type == "cuda" else None
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_latency = total_time / iterations
    throughput = (B * iterations) / total_time
    
    print(f"\n--- Performance Summary ---")
    print(f"Average Latency (Batch 256): {avg_latency*1000:.4f} ms")
    print(f"Total pipeline throughput: {throughput:.2f} items/sec")
    
    # Estimate epoch impact
    NUM_SAMPLES = 83000
    estimated_overhead = (NUM_SAMPLES / B) * avg_latency
    print(f"Estimated FULL OVERHEAD per epoch (83k samples): {estimated_overhead:.4f} seconds")
    
    if estimated_overhead < 7.0:
        print("\n[SUCCESS] Overhead is well within the 7-second limit.")
    else:
        print(f"\n[WARNING] Overhead ({estimated_overhead:.1f}s) exceeds the 7-second preference.")

if __name__ == "__main__":
    benchmark_full_pipeline()
