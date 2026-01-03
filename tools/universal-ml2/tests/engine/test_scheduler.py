import pytest
import torch
import os
import sys
from unittest.mock import MagicMock

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.engine.scheduler import WarmupCosineDecay, GenericScheduler

def test_warmup_cosine_decay():
    """Test LR changes."""
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.randn(1))], lr=1.0)
    
    # Warmup 10 steps, Total 100. Base LR 1.0
    scheduler = WarmupCosineDecay(optimizer, warmup_steps=10, total_steps=100)
    
    # Step 0 -> LR ~ 0 (or 0.1 if linear start)
    optimizer.step()
    scheduler.step()
    lr_0 = optimizer.param_groups[0]['lr']
    
    # Step 10 -> LR = 1.0 (End of warmup)
    for _ in range(9): 
        optimizer.step()
        scheduler.step()
    lr_10 = optimizer.param_groups[0]['lr']
    assert lr_10 == pytest.approx(1.0)
    
    # Step 100 -> LR = 0.0 (End of decay)
    for _ in range(90): 
        optimizer.step()
        scheduler.step()
    lr_100 = optimizer.param_groups[0]['lr']
    assert lr_100 == pytest.approx(0.0, abs=1e-5)

def test_generic_scheduler():
    """Test updating arbitrary object attributes."""
    class DummyObj:
        def __init__(self):
            self.value = 0.0
            
    obj = DummyObj()
    
    # Value goes from 0.0 to 1.0 over 10 steps
    scheduler = GenericScheduler(
        target=obj,
        attr="value",
        start_value=0.0,
        end_value=1.0,
        total_steps=10
    )
    
    scheduler.step() # Step 1: 0.1
    assert obj.value == pytest.approx(0.1)
    
    for _ in range(4): scheduler.step() # Step 5: 0.5
    assert obj.value == pytest.approx(0.5)
