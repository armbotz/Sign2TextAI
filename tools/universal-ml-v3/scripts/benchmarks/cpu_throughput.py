import time
import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from src.core.config import AppConfig
from src.data.adapters.runtime import RuntimeAdapter
from src.data.loader import make_dataloader

@hydra.main(config_path="../../config", config_name="defaults", version_base="1.3")
def main(cfg: DictConfig):
    # Convert to Pydantic
    container = OmegaConf.to_container(cfg, resolve=True)
    config = AppConfig(**container)
    
    print(f"Benchmarking Data Loading...")
    print(f"Batch Size: {config.training.batch_size}")
    print(f"Num Workers: {config.data.num_workers}")
    print(f"Prefetch: {config.data.prefetch_factor}")
    print(f"Augmentation: {config.data.augmentation.enabled}")
    
    try:
        adapter = RuntimeAdapter(config.data, split="train")
    except Exception as e:
        print(f"Failed to init adapter: {e}")
        return

    loader = make_dataloader(adapter, config, shuffle=True)
    
    count = 0
    limit = 2000 # Benchmark 2000 samples
    
    start_time = time.time()
    
    # Iterate
    for i, batch in enumerate(tqdm(loader)):
        bs = batch["features"].shape[0]
        count += bs
        
        # Access data to ensure it's loaded
        _ = batch["features"].max()
        
        if count >= limit:
            break
            
    end_time = time.time()
    duration = end_time - start_time
    throughput = count / duration
    
    print(f"\nResults:")
    print(f"Processed {count} samples in {duration:.2f} seconds.")
    print(f"Throughput: {throughput:.2f} samples/sec")
    print(f"Batch Throughput: {throughput / config.training.batch_size:.2f} batches/sec")

if __name__ == "__main__":
    main()
