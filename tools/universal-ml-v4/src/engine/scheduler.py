import math
import torch
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from typing import Dict, Any, Tuple, Optional, Union

class WarmupDecayScheduler(LRScheduler):
    """
    Linearly warms up for warmup_steps.
    Then decays (linear or cosine) to min_lr over (decay_steps).
    If training continues past the total steps, LR stays safely at min_lr (no bouncing).
    """
    def __init__(self, optimizer, warmup_steps: int, decay_steps: int, decay_type: str = "cosine", min_lr: float = 1e-6):
        self.warmup_steps = warmup_steps
        self.decay_steps = decay_steps
        self.decay_type = decay_type
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        step = self.last_epoch
        
        # Phase 1: Linear Warmup
        if step < self.warmup_steps:
            return [base_lr * (step + 1) / max(1, self.warmup_steps) for base_lr in self.base_lrs]
        
        # Phase 2: Decaying
        decay_step = step - self.warmup_steps
        progress = min(1.0, decay_step / max(1, self.decay_steps))
        
        lrs = []
        for base_lr in self.base_lrs:
            if self.decay_type == "cosine":
                # Cosine annealing from base_lr to min_lr
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
            else: # "linear"
                lr = base_lr - (base_lr - self.min_lr) * progress
            lrs.append(max(self.min_lr, lr))
        return lrs
        
class ConstantScheduler(LRScheduler):
    """
    Returns the same LR for all steps.
    Simple, stable, used for overfit checks.
    """
    def get_lr(self):
        return [base_lr for base_lr in self.base_lrs]

def get_scheduler(
    optimizer: torch.optim.Optimizer, 
    config: Dict[str, Any], 
    total_steps: int = None,
    steps_per_epoch: int = 1
) -> Tuple[Optional[Union[LRScheduler, ReduceLROnPlateau]], bool]:
    """
    Instantiate scheduler from config.
    """
    s_type = config.get("type", "cosine_decay")
    
    if s_type == "plateau":
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config.get("factor", 0.5),
            patience=config.get("patience", 5),
            min_lr=config.get("min_lr", 1e-6),
        )
        return scheduler, True  # epoch-level stepping with metric
    
    # Extract structural epochs (default 0 warmup, 100 decay)
    warmup_epochs = config.get("warmup_epochs", 0)
    # Parse legacy warmup_steps as epochs to fix the prior bug
    if "warmup_steps" in config and warmup_epochs == 0:
        warmup_epochs = config["warmup_steps"]
        
    warmup_steps = warmup_epochs * steps_per_epoch
    
    # Calculate exactly how many steps the decay phase should last
    decay_epochs = config.get("decay_epochs", config.get("epochs", 100)) - warmup_epochs
    decay_steps = decay_epochs * steps_per_epoch
    
    min_lr = config.get("min_lr", 1e-6)
    
    if s_type in ["cosine", "cosine_decay"]:
        scheduler = WarmupDecayScheduler(optimizer, warmup_steps, decay_steps, "cosine", min_lr)
    elif s_type in ["linear", "linear_decay"]:
        scheduler = WarmupDecayScheduler(optimizer, warmup_steps, decay_steps, "linear", min_lr)
    elif s_type == "constant":
        scheduler = ConstantScheduler(optimizer)
    else:
        return None, False
        
    return scheduler, False
