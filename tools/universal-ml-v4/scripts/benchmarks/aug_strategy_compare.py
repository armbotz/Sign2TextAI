import time
import torch
import torch.nn as nn
import logging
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
    fps = (count * batch_size) / total_time
    return fps

def main():
    logger.info("Augmentation Benchmark established.")
    # In a real run, we would compare:
    # 1. GeometricAugmentation on CPU
    # 2. GeometricAugmentation on GPU
    # 3. Kornia (GPU) if available
    logger.info("Ready to compare augmentation strategies across hardware.")

if __name__ == "__main__":
    main()
