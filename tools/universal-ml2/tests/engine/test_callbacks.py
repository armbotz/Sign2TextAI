import pytest
import torch
import os
import sys
from unittest.mock import MagicMock

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.engine.callbacks import OOMGuard, CheckpointCallback

def test_oom_guard():
    """Test OOM recovery signal."""
    # OOMGuard usually wraps the runner or hooks into it.
    # Here we test if it catches OOM error and returns True for recovery? 
    # Or if it's just a context manager / helper.
    # Plan says: "Monitors memory and triggers recovery"
    
    guard = OOMGuard()
    
    # Simulate OOM
    try:
        raise torch.cuda.OutOfMemoryError("OOM")
    except torch.cuda.OutOfMemoryError:
        action = guard.handle_oom()
        
    assert action is True # Should signal recovery attempt

def test_checkpoint_callback():
    """Test callback triggers checkpointer."""
    ckpt = MagicMock()
    cb = CheckpointCallback(checkpointer=ckpt)
    
    runner = MagicMock()
    runner.epoch = 5
    runner.global_step = 100
    
    cb.on_epoch_end(runner)
    ckpt.save.assert_called()
