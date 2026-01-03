import torch
import os
import shutil
import glob
from typing import Dict, Any, Optional

class Checkpointer:
    """
    Handles saving and loading of model checkpoints.
    Attributes:
        save_dir: Directory where checkpoints are saved.
        keep_last_k: Number of recent checkpoints to keep.
        best_metric_vals: Dictionary tracking best metric values (e.g., {'val_wer': 0.1})
    """
    def __init__(self, save_dir: str, keep_last_k: int = 3):
        self.save_dir = save_dir
        self.keep_last_k = keep_last_k
        self.best_metric_vals: Dict[str, float] = {}

    def save(self, 
             state_dict: Dict[str, Any], 
             filename: str, 
             is_best: bool = False,
             metric_name: Optional[str] = None):
        """
        Saves checkpoint atomically.
        """
        path = os.path.join(self.save_dir, filename)
        tmp_path = path + ".tmp"
        
        # Atomic Write
        torch.save(state_dict, tmp_path)
        if os.path.exists(path):
            os.remove(path)
        os.rename(tmp_path, path)
        
        if is_best and metric_name:
            # Copy to "best_metric.ckpt"
            best_path = os.path.join(self.save_dir, f"best_{metric_name}.ckpt")
            shutil.copyfile(path, best_path)

    def load(self, path: str, device: torch.device) -> Dict[str, Any]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return torch.load(path, map_location=device)
    
    def get_last_checkpoint(self) -> Optional[str]:
        # Logic to find 'last.ckpt' or sort by time/step
        # For now, simplistic
        last = os.path.join(self.save_dir, "last.ckpt")
        if os.path.exists(last):
            return last
        return None
