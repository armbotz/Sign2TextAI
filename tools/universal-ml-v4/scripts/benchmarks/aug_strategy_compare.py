import time
import torch
import torch.nn as nn
import logging
import argparse
from src.data.augmentation.geometric import GeometricAugmentation
from src.data.augmentation.signal import SignalAugmentation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AugStrategy")

def measure_strategy(strategy: nn.Module, batch_size: int, device: str, duration: int = 5) -> float:
    """
    Run dummy loop with specific aug strategy on specific device.
    """
    # Create dummy data: (B, T, V, C)
    data = torch.randn(batch_size, 100, 86, 3).to(device)
    strategy = strategy.to(device)
    
    count = 0
    start = time.time()
    while time.time() - start < duration:
        _ = strategy(data)
        count += 1
        
    end = time.time()
    total_time = end - start
    fps = (count * batch_size) / (total_time + 1e-9)
    return fps

def main():
    parser = argparse.ArgumentParser(description="Augmentation Strategy Comparison")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--duration", type=int, default=5)
    args = parser.parse_args()

    logger.info(f"Comparing augmentation strategies (Batch: {args.batch_size})...")
    
    # 1. Geometric CPU
    geo_aug = GeometricAugmentation({"rotation_range": 30, "scale_range": 0.2})
    fps_cpu = measure_strategy(geo_aug, args.batch_size, "cpu", args.duration)
    logger.info(f"Geometric (CPU): {fps_cpu:.2f} items/s")
    
    # 2. Geometric GPU (if available)
    if torch.cuda.is_available():
        fps_gpu = measure_strategy(geo_aug, args.batch_size, "cuda", args.duration)
        logger.info(f"Geometric (GPU): {fps_gpu:.2f} items/s")
        
    logger.info("Ready to recommend augmentation strategy based on these results.")

if __name__ == "__main__":
    main()
