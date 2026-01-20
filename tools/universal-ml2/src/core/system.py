import platform
import gc
import ctypes
import os
import random
import numpy as np
import torch

def set_seed(seed: int):
    """
    Sets global seeds for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class System:
    """
    Operating System level utilities and optimizations.
    """
    
    @staticmethod
    def set_high_priority():
        """
        Sets the current process priority to High.
        Useful for assuring training doesn't get throttled by Windows.
        """
        if platform.system() == "Windows":
            try:
                # HIGH_PRIORITY_CLASS = 0x00000080
                # ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
                pid = ctypes.windll.kernel32.GetCurrentProcess()
                ctypes.windll.kernel32.SetPriorityClass(pid, 0x00000080)
                print("Process Priority set to HIGH.")
            except Exception as e:
                print(f"Failed to set process priority: {e}")
        else:
            # Unix-like systems usually require 'nice' command usage, skipping for now
            pass

    @staticmethod
    def gc_collect():
        """
        Force garbage collection.
        Helpful between heavy validation loops or sweeps.
        """
        gc.collect()
