import pytest
import torch
import torch.nn as nn
from src.engine.scheduler import get_scheduler, WarmupScheduler

def test_create_cosine():
    model = nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    config = {"type": "cosine", "epochs": 10}
    
    scheduler = get_scheduler(optimizer, config)
    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)

def test_warmup_logic():
    """
    Config: warmup_steps=10.
    Expect: Returned scheduler starts at 0.1 * 1/10 = 0.01
    """
    model = nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    config = {"type": "cosine", "epochs": 10, "warmup_steps": 10}
    
    scheduler = get_scheduler(optimizer, config)
    assert isinstance(scheduler, WarmupScheduler)
    
    # First step
    lrs = scheduler.get_last_lr()
    assert pytest.approx(lrs[0]) == 0.01
