import torch.optim.lr_scheduler as lr_scheduler
from typing import Dict, Any

class LRScheduler:
    """
    Wrapper around PyTorch schedulers.
    """
    def __init__(self, optimizer, config: Dict[str, Any]):
        self.optimizer = optimizer
        self.config = config
        self.scheduler = self._create_scheduler()

    def _create_scheduler(self):
        s_type = self.config.get("type", "step")
        
        if s_type == "step":
            return lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.get("step_size", 10),
                gamma=self.config.get("gamma", 0.1)
            )
        elif s_type == "cosine":
            return lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get("t_max", 100)
            )
        # Add more mappings as needed
        return None

    def step(self):
        if self.scheduler:
            self.scheduler.step()
    
    def state_dict(self):
        return self.scheduler.state_dict() if self.scheduler else {}

    def load_state_dict(self, state_dict):
        if self.scheduler:
            self.scheduler.load_state_dict(state_dict)
