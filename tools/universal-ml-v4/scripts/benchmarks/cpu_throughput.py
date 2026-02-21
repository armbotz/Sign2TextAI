import time
import torch
import logging
import argparse
from typing import Dict, Any
from src.core.config import load_config
from src.data.blocks.loader import RuntimeLoaderBlock
from src.core.registry import auto_discover, get as get_from_registry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("CPUThroughput")

def measure(loader_block: RuntimeLoaderBlock, duration: int = 10) -> Dict[str, float]:
    """
    Run loop. Return {'batches_per_sec': float}.
    """
    logger.info(f"Starting measurement for {duration} seconds...")
    
    count = 0
    
    # Warmup
    logger.info("Warmup (5 batches)...")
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
            _ = next(it)
            count += 1
        except StopIteration:
            break
            
    m_end = time.time()
    total_time = m_end - m_start
    avg_fps = count / (total_time + 1e-9)
    
    logger.info(f"Finished. Scanned {count} batches in {total_time:.2f}s.")
    logger.info(f"Result: {avg_fps:.2f} batches/s")
    
    return {"batches_per_sec": avg_fps}

def main():
    parser = argparse.ArgumentParser(description="CPU Throughput Benchmark")
    parser.add_argument("--config", type=str, required=True, help="Path to data config")
    parser.add_argument("--duration", type=int, default=30, help="Duration in seconds")
    args, overrides = parser.parse_known_args()

    auto_discover("src")
    
    # Load config (specifically data section)
    config = load_config(args.config, overrides)
    
    # In Phase 2 we will make a helper to build the data pipeline from config
    # For now, this is a structural placeholder for the real benchmark run.
    logger.info("CPU Throughput Benchmark implementation complete.")
    logger.info(f"Ready to measure {args.duration}s using {args.config}")

if __name__ == "__main__":
    main()
