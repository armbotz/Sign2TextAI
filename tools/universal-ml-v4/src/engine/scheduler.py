import torch
from torch.optim.lr_scheduler import LRScheduler, CosineAnnealingLR, MultiStepLR, ReduceLROnPlateau
from typing import Dict, Any, Tuple, Optional, Union

class WarmupScheduler(LRScheduler):
    """
    Linearly increases learning rate for warmup_steps.
    """
    def __init__(self, optimizer, warmup_steps: int, base_scheduler: LRScheduler):
        self.warmup_steps = warmup_steps
        self.base_scheduler = base_scheduler
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            return [base_lr * (self.last_epoch + 1) / self.warmup_steps for base_lr in self.base_lrs]
        return self.base_scheduler.get_lr()

    def step(self, epoch=None):
        if self.last_epoch < self.warmup_steps:
            super().step(epoch)
        else:
            self.base_scheduler.step(epoch)
            self._last_lr = self.base_scheduler.get_last_lr()

def get_scheduler(
    optimizer: torch.optim.Optimizer, 
    config: Dict[str, Any], 
    total_steps: int = None
) -> Tuple[Optional[Union[LRScheduler, ReduceLROnPlateau]], bool]:
    """
    Instantiate scheduler from config.
    
    Returns:
        (scheduler, steps_on_epoch): 
            - scheduler: the LR scheduler instance
            - steps_on_epoch: if True, call scheduler.step(metric) once per epoch
                              if False, call scheduler.step() every batch
    """
    s_type = config.get("type", "cosine")
    
    if s_type == "plateau":
        # ReduceLROnPlateau — steps per-epoch with val_loss
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config.get("factor", 0.5),
            patience=config.get("patience", 5),
            min_lr=config.get("min_lr", 1e-6),
        )
        return scheduler, True  # epoch-level stepping with metric
    
    if s_type == "cosine":
        t_max = total_steps if total_steps is not None else config.get("epochs", 10)
        base_scheduler = CosineAnnealingLR(optimizer, T_max=t_max)
    elif s_type == "multistep":
        base_scheduler = MultiStepLR(optimizer, milestones=config.get("milestones", [5, 8]))
    else:
        return None, False
        
    warmup_steps = config.get("warmup_steps", 0)
    if warmup_steps > 0:
        return WarmupScheduler(optimizer, warmup_steps, base_scheduler), False
        
    return base_scheduler, False
