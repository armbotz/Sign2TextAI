import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

class WarmupPlateauScheduler:
    """
    Custom Scheduler:
    1. Warmup: Linearly increases LR from initial_lr to max_lr over warmup_epochs.
    2. Plateau: Switches to ReduceLROnPlateau monitoring val_loss.
    """
    def __init__(self, optimizer, warmup_epochs, max_lr, initial_lr=1e-7, 
                 patience=3, factor=0.5, mode='min', verbose=False):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.max_lr = max_lr
        self.initial_lr = initial_lr
        self.verbose = verbose
        
        # Plateau Scheduler (Lazy init? No, init now)
        self.plateau = ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience
        )
        
        # Internal State
        self.last_epoch = 0
        self.in_warmup = True
        
        # Initial Set
        self._set_lr(self.initial_lr)

    def step(self, metrics):
        """
        Called once per epoch with validation metrics (val_loss).
        """
        self.last_epoch += 1
        
        if self.last_epoch <= self.warmup_epochs:
            # Warmup Phase
            # Linear Interpolation: Init -> Max
            progress = self.last_epoch / self.warmup_epochs
            new_lr = self.initial_lr + (self.max_lr - self.initial_lr) * progress
            self._set_lr(new_lr)
            if self.verbose:
                print(f"🔥 Warmup Epoch {self.last_epoch}/{self.warmup_epochs}: LR set to {new_lr:.6f}")
        else:
            # Plateau Phase
            metrics_val = metrics
            # In case metrics is a dict (engine passes just the float usually for plateau)
            # The interface in pytorch.py calls scheduler.step(val_loss)
            self.plateau.step(metrics_val)
            
    def _set_lr(self, lr):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def state_dict(self):
        return {
            'last_epoch': self.last_epoch,
            'plateau': self.plateau.state_dict()
        }

    def load_state_dict(self, state_dict):
        self.last_epoch = state_dict['last_epoch']
        self.plateau.load_state_dict(state_dict['plateau'])
