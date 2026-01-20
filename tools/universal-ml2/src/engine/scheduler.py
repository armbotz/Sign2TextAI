import math
import torch
from torch.optim.lr_scheduler import _LRScheduler

class WarmupCosineDecay(_LRScheduler):
    """
    Linear Warmup + Cosine Decay.
    """
    def __init__(self, optimizer, warmup_steps, total_steps, eta_min=0.0, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch
        
        if step < self.warmup_steps:
            # Linear warmup
            alpha = step / float(max(1, self.warmup_steps))
            return [base_lr * alpha for base_lr in self.base_lrs]
            
        elif step > self.total_steps:
            return [self.eta_min for _ in self.base_lrs]
            
        else:
            # Cosine decay
            progress = (step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
            # 0.5 * (1 + cos(pi * progress)) goes from 1.0 to 0.0
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return [self.eta_min + (base_lr - self.eta_min) * factor for base_lr in self.base_lrs]

class GenericScheduler:
    """
    Linear scheduler for arbitrary object attributes.
    e.g. model.ctc_weight, dataset.mask_prob
    """
    def __init__(self, target, attr, start_value, end_value, total_steps):
        self.target = target
        self.attr = attr
        self.start_value = start_value
        self.end_value = end_value
        self.total_steps = total_steps
        self.current_step = 0
        
    def step(self):
        self.current_step += 1
        progress = min(1.0, self.current_step / float(max(1, self.total_steps)))
        
        value = self.start_value + (self.end_value - self.start_value) * progress
        setattr(self.target, self.attr, value)
        return value
