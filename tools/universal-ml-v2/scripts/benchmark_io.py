
import time
import torch
import torch.utils.data
from tqdm import tqdm
import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.core.config_parser import ConfigParser
from src.data.io import ParquetDataset
from src.data.loader import PadCollate, HybridBucketSampler

def benchmark(config_path):
    print(f"Benchmarking Config: {config_path}")
    config = ConfigParser.load(config_path)
    
    # 1. Setup Data
    train_pattern = config["data"]["train_pattern"]
    print(f"Loading Dataset: {train_pattern}")
    
    train_ds = ParquetDataset(
        glob_pattern=train_pattern,
        feature_columns=list(config["task"].get("input_mapping", {}).values()),
        target_column="sentence",
        split="train"
    )
    
    # 2. Sampler
    print("Initializing Sampler...")
    lengths = train_ds.get_column("length")
    max_vram = config["training"].get("max_vram_tokens", 60000)
    batch_size = config["training"]["batch_size"]
    
    sampler = HybridBucketSampler(
        train_ds, 
        batch_size=batch_size, 
        lengths=lengths, 
        shuffle=True,
        max_vram_tokens=max_vram
    )
    print(f"Sampler: {len(sampler)} batches.")

    # 3. Loader
    num_workers = config["data"].get("num_workers", 4)
    print(f"DataLoader: num_workers={num_workers}")
    
    loader = torch.utils.data.DataLoader(
        train_ds,
        batch_sampler=sampler, # Use batch_sampler instead of sampler+batch_size
        num_workers=num_workers,
        collate_fn=PadCollate(dim=0),
        pin_memory=True,
        persistent_workers=(num_workers > 0)
    )
    
    # 4. Loop
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target Device: {device}")
    
    print("Starting Warmup (5 batches)...")
    iterator = iter(loader)
    for _ in range(5):
        batch = next(iterator)
        
    print("Starting Benchmark...")
    start_time = time.time()
    data_wait_times = []
    gpu_transfer_times = []
    
    t0 = time.time()
    
    # Limit to N batches to save time
    LIMIT_BATCHES = 100
    
    for i, batch in enumerate(tqdm(loader, total=min(len(loader), LIMIT_BATCHES))):
        if i >= LIMIT_BATCHES: break
        
        t1 = time.time()
        data_wait = t1 - t0
        data_wait_times.append(data_wait)
        
        # Simulate Transfer
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                v = v.to(device, non_blocking=True)
        
        # Simulate minimal compute (sync)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            
        t2 = time.time()
        transfer_time = t2 - t1
        gpu_transfer_times.append(transfer_time)
        
        t0 = time.time()

    total_time = time.time() - start_time
    
    avg_load = np.mean(data_wait_times)
    avg_transfer = np.mean(gpu_transfer_times)
    
    print("\nResults:")
    print(f"Total Time: {total_time:.2f}s for {LIMIT_BATCHES} batches")
    print(f"Avg Batch Load Time (CPU/IO): {avg_load*1000:.2f} ms")
    print(f"Avg GPU Transfer Time: {avg_transfer*1000:.2f} ms")
    print(f"Est. Max Throughput: {1.0/(avg_load + avg_transfer):.2f} batches/sec")
    
    if avg_load > avg_transfer * 10:
         print("\n>>> CONCLUSION: SEVERE CPU/IO BOTTLENECK detected.")
    else:
         print("\n>>> CONCLUSION: Balanced or GPU bound.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/benchmark_io.py config.yaml")
    else:
        benchmark(sys.argv[1])
