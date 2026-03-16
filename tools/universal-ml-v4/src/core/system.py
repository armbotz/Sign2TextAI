import os
import platform
import gc
import psutil

try:
    import torch
except ImportError:
    torch = None

def set_high_priority():
    """
    Set process priority to HIGH (Windows only).
    """
    if platform.system() == "Windows":
        try:
            p = psutil.Process(os.getpid())
            p.nice(psutil.HIGH_PRIORITY_CLASS)
        except Exception as e:
            print(f"Warning: Failed to set high priority: {e}")
    else:
        print("Warning: High priority setting is only supported on Windows (or requires root on Linux)")

def clear_gpu_memory():
    """
    Force GC and empty CUDA cache.
    """
    gc.collect()
    if torch and torch.cuda.is_available():
        torch.cuda.empty_cache()

def worker_init_fn(worker_id: int):
    """
    Set random seeds for dataloader workers.
    """
    import numpy as np
    import random
    
    # Ensure seed is derived from torch global seed for reproducibility
    if torch:
        base_seed = int(torch.initial_seed())
    else:
        base_seed = random.randint(0, 2**32 - 1)
        
    seed = (base_seed + worker_id) % (2**32)
    
    np.random.seed(seed)
    random.seed(seed)
    if torch:
        torch.manual_seed(seed)

def _try_batch_size(model, loader, device, batch_size):
    # This is a placeholder logic. In real implementation, 
    # we would clone the loader with new batch size and run one step.
    # For now, we delegate the logic to the caller or mock it.
    return True

def calibrate_batch_size(model, loader, device, max_search: int = 64) -> int:
    """
    Binary search for max safe batch size.
    """
    low = 1
    high = max_search
    optimal = 1
    
    while low <= high:
        mid = (low + high) // 2
        success = _try_batch_size(model, loader, device, mid)
        
        if success:
            optimal = mid
            low = mid + 1
        else:
            high = mid - 1
            
    return optimal
