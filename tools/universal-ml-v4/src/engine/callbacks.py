import torch
import os
import glob
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

class CheckpointManager:
    """
    Handles saving and loading of model artifacts.
    Supports 'Best' metric tracking.
    """
    def __init__(self, run_dir: str, config: Dict[str, Any]):
        self.enabled = config.get("enabled", True)
        self.ckpt_dir = os.path.join(run_dir, "checkpoints")
        if self.enabled:
            os.makedirs(self.ckpt_dir, exist_ok=True)
        
        self.track_metric = config.get("monitor_metric", "val_loss")
        self.mode = config.get("monitor_mode", "min") # 'min' or 'max'
        self.save_top_k = config.get("save_top_k", 3)
        
        self.best_score = float('inf') if self.mode == "min" else float('-inf')
        self.top_k_checkpoints = [] # List of (score, path)

    def save(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer, 
             metrics: Dict[str, float], epoch: int, step: int):
        """
        Save 'last.ckpt' and track 'best'.
        """
        if not self.enabled:
            return
            
        state = {
            "epoch": epoch,
            "step": step,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics
        }
        
        # Save last
        last_path = os.path.join(self.ckpt_dir, "last.ckpt")
        torch.save(state, last_path)
        
        # Check if best
        current_score = metrics.get(self.track_metric)
        if current_score is not None:
            is_best = False
            if self.mode == "min":
                if current_score < self.best_score:
                    is_best = True
            else:
                if current_score > self.best_score:
                    is_best = True
                    
            if is_best:
                self.best_score = current_score
                best_path = os.path.join(self.ckpt_dir, f"best_{self.track_metric}.ckpt")
                torch.save(state, best_path)
                logger.info(f"✅New best {self.track_metric}: {current_score:.4f}. Saved to {best_path}")

    def load(self, model: torch.nn.Module, ckpt_path: str, optimizer: Optional[torch.optim.Optimizer] = None):
        """
        Load state dicts.
        """
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        if optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            
        logger.info(f"Restored from {ckpt_path} (Epoch: {checkpoint.get('epoch')})")
        return checkpoint
