import pytest
import torch
import torch.nn as nn
from src.engine.scheduler import LRScheduler

def test_lr_scheduler_step():
    model = nn.Linear(10, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    
    # Mock config: Warmup for 10 steps, then Cosine
    # But PyTorch schedulers usually need epochs or total steps.
    # Our wrapper might simplify this.
    
    # Simple Linear Decay for test
    # StepLR: decay every step
    config = {
        "type": "step",
        "step_size": 1,
        "gamma": 0.5
    }
    
    scheduler = LRScheduler(optimizer, config)
    
    assert optimizer.param_groups[0]["lr"] == 0.1
    
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == 0.05
    
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == 0.025

def test_warmup_cosine():
    # Placeholder for more complex scheduler test logic
    # Just ensuring factory works
    model = nn.Linear(10, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    
    # We might not implement WarmupCosine manually if we just wrap torch
    # But standard "linear_warmup_cosine" is common.
    pass
