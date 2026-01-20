import os
import gc
import sys

def set_high_priority():
    """
    Sets the process priority to High on Windows.
    Useful for preventing UI lag from throttling the training.
    """
    if sys.platform == "win32":
        try:
            import psutil
            p = psutil.Process(os.getpid())
            p.nice(psutil.HIGH_PRIORITY_CLASS)
            print("System: Process Priority set to HIGH")
        except Exception as e:
            print(f"System: Failed to set priority: {e}")

def force_gc():
    gc.collect()
    # If using torch, clear cache too?
    # torch.cuda.empty_cache() # Use sparingly, causes fragmentation
