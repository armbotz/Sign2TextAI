import os
import sys
import random
import numpy as np
import torch

class System:
    """
    System-level utilities for hardware and environment.
    """

    @staticmethod
    def set_high_priority():
        """
        Sets the process priority to HIGH on Windows.
        Crucial for preventing background throttling.
        """
        if sys.platform == "win32":
            try:
                import psutil
                p = psutil.Process(os.getpid())
                p.nice(psutil.HIGH_PRIORITY_CLASS)
                print("[System] Process priority set to HIGH.")
            except ImportError:
                print("[System] Warning: psutil not installed. Could not set process priority.")
            except Exception as e:
                print(f"[System] Warning: Failed to set process priority: {e}")

    @staticmethod
    def seed_everything(seed: int):
        """
        Sets seeds for all random number generators.
        """
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print(f"[System] Global seed set to {seed}")
