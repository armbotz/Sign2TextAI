from abc import ABC, abstractmethod
from typing import Dict, Any

class Callback(ABC):
    def on_train_start(self, runner): pass
    def on_epoch_end(self, runner, epoch: int, metrics: Dict[str, float]) -> bool:
        """
        Return True to stop training.
        """
        return False

class EarlyStopping(Callback):
    def __init__(self, monitor: str = "val_wer", patience: int = 5, mode: str = "min"):
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.best_score = float('inf') if mode == "min" else float('-inf')
        self.wait = 0
        
    def on_epoch_end(self, runner, epoch: int, metrics: Dict[str, float]) -> bool:
        current = metrics.get(self.monitor)
        if current is None:
            # Metric not found?
            return False
            
        improved = (current < self.best_score) if self.mode == "min" else (current > self.best_score)
        
        if improved:
            self.best_score = current
            self.wait = 0
            # Save best checkpoint is handled by Checkpointer explicitly in Runner usually,
            # or we can trigger it here via runner reference
        else:
            self.wait += 1
            if self.wait >= self.patience:
                print(f"Early Stopping triggered at epoch {epoch}")
                return True
        return False

class ModelSummary(Callback):
    def on_train_start(self, runner):
        model = runner.model
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model Parameters: {params:,}")
