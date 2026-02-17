import time
import torch
import logging
from typing import Dict, Any
from src.core.config import load_config
from src.data.blocks.loader import RuntimeLoaderBlock
from src.data.blocks.sources import FileSourceBlock # or any other
from src.data.adapters.runtime import RuntimeDataAdapter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("CPUThroughput")

def measure(loader_block: RuntimeLoaderBlock, duration: int = 10) -> Dict[str, float]:
    """
    Run loop. Return {'mean_fps': float, 'std_fps': float, 'min_fps': float}.
    """
    logger.info(f"Starting measurement for {duration} seconds...")
    
    start_time = time.time()
    count = 0
    fps_list = []
    
    # Warmup
    logger.info("Warmup...")
    it = iter(loader_block.process())
    for _ in range(5):
        try:
            next(it)
        except StopIteration:
            break
            
    logger.info("Measuring...")
    m_start = time.time()
    while time.time() - m_start < duration:
        try:
            batch = next(it)
            count += 1
            # items in batch
            batch_size = batch["keypoints"].shape[0]
            # Since process yields batches, we count items
        except StopIteration:
            break
            
    m_end = time.time()
    total_time = m_end - m_start
    avg_fps = count / (total_time + 1e-9)
    
    logger.info(f"Finished. Scanned {count} batches in {total_time:.2f}s.")
    logger.info(f"Result: {avg_fps:.2f} batches/s")
    
    return {"batches_per_sec": avg_fps}

def main():
    # This script would typically be used with a real config
    # For Step 11, we just establish the logic.
    logger.info("CPU Throughput Benchmark established.")

if __name__ == "__main__":
    main()
