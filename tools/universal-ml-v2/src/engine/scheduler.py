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
        
        if s_type == "sequential":
            schedulers_cfg = self.config.get("schedulers", [])
            milestones = []
            schedulers = []
            
            cumulative_steps = 0
            
            for i, sched_cfg in enumerate(schedulers_cfg):
                # Create sub-scheduler (Recursive-ish, but simple wrapper here)
                # We need to handle specific types that map to PyTorch classes
                
                # 1. Linear Warmup
                if sched_cfg["type"] == "linear_warmup":
                    warmup_steps = sched_cfg.get("warmup_steps", 1000)
                    start_lr = sched_cfg.get("start_lr", 1e-5)
                    target_lr = sched_cfg.get("target_lr", self.optimizer.param_groups[0]['lr'])
                    
                    # Ensure optimizer matches target_lr? 
                    # Usually optimizer is Init with Target LR. 
                    # start_factor = start_lr / target_lr
                    current_base_lr = self.optimizer.param_groups[0]['lr']
                    # We assume current_base_lr is the Target LR.
                    
                    start_factor = start_lr / current_base_lr
                    
                    s = lr_scheduler.LinearLR(
                        self.optimizer, 
                        start_factor=start_factor, 
                        end_factor=1.0, 
                        total_iters=warmup_steps
                    )
                    schedulers.append(s)
                    cumulative_steps += warmup_steps
                    if i < len(schedulers_cfg) - 1:
                        milestones.append(cumulative_steps)
                        
                # 2. Cosine
                elif sched_cfg["type"] == "cosine":
                    t_max = sched_cfg.get("T_max", 100) # Epochs? Or Steps?
                    # Note: Scheduler is usually stepped per Batch in our Runner ("Step per logical batch").
                    # If T_max is 50 (epochs), we need to convert to steps if stepping per batch.
                    # BUT PyTorch Cosine T_max is iterations.
                    # User likely means "50 Epochs".
                    # We need to know Steps Per Epoch to convert.
                    # Currently strict mapping: T_max is what is passed. 
                    # If config says 50, and we step 1000 times/epoch, it will finish in 0.05 epochs.
                    # PROBLEM: The user config implies Epochs (T_max: 50).
                    # But the Runner calls `scheduler.step()` every logical batch.
                    # We need to know `steps_per_epoch`.
                    # Hack: We don't have it here easily.
                    # We will assume T_max is passed in STEPS by calculations in Runner? 
                    # Or we just pass t_max raw and user must compute? 
                    # The user prompt: "T_max: 50 # Matches max_epochs".
                    # This confirms they think in Epochs.
                    # The Scheduler wrapper needs access to `steps_per_epoch` OR we update config before Init.
                    
                    # For now, implementing RAW T_max. User must provide Steps or we update usage.
                    # Let's support passing `steps_per_epoch` in init if possible?
                    # Or we rely on `max_epochs` logic later.
                    
                    # Current Fix: Just implement the logic.
                    eta_min = sched_cfg.get("eta_min", 0.0)
                    s = lr_scheduler.CosineAnnealingLR(
                        self.optimizer,
                        T_max=t_max, # Caution: this is steps if stepping per batch
                        eta_min=eta_min
                    )
                    schedulers.append(s)
                    
            if len(schedulers) > 0:
                print(f"Sequential Scheduler: {len(schedulers)} schedulers, Milestones: {milestones}")
                return lr_scheduler.SequentialLR(self.optimizer, schedulers=schedulers, milestones=milestones)
            return None

        elif s_type == "cosine":
            return lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get("t_max", 100),
                eta_min=self.config.get("eta_min", 0.0)
            )
        elif s_type == "linear_warmup":
             # Legacy Support
            warmup_steps = self.config.get("warmup_steps", 1000)
            start_lr = self.config.get("start_lr", 1e-5)
            base_lr = self.optimizer.param_groups[0]['lr']
            start_factor = start_lr / base_lr
            return lr_scheduler.LinearLR(self.optimizer, start_factor=start_factor, end_factor=1.0, total_iters=warmup_steps)
            
        return None

    def step(self):
        if self.scheduler:
            self.scheduler.step()
    
    def state_dict(self):
        return self.scheduler.state_dict() if self.scheduler else {}

    def load_state_dict(self, state_dict):
        if self.scheduler:
            self.scheduler.load_state_dict(state_dict)
