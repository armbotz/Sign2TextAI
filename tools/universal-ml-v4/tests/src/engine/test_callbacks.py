import pytest
import torch
import torch.nn as nn
import os
import tempfile
from src.engine.callbacks import CheckpointManager

class MockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(1, 1)

def test_save_best_metric():
    """
    Save with val_loss=0.5 (best). Then save with val_loss=0.6 (worse).
    Expect: best_val_loss.ckpt corresponds to the 0.5 state.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {"monitor_metric": "val_loss", "monitor_mode": "min"}
        manager = CheckpointManager(tmpdir, config)
        
        model = MockModel()
        optimizer = torch.optim.Adam(model.parameters())
        
        # 1. Save best (0.5)
        manager.save(model, optimizer, {"val_loss": 0.5}, epoch=1, step=10)
        assert manager.best_score == 0.5
        best_path = os.path.join(tmpdir, "checkpoints", "best_val_loss.ckpt")
        assert os.path.exists(best_path)
        
        # 2. Save worse (0.6)
        manager.save(model, optimizer, {"val_loss": 0.6}, epoch=2, step=20)
        assert manager.best_score == 0.5 # Still 0.5
        
        # Load best and check epoch
        state = manager.load(model, best_path)
        assert state["epoch"] == 1

def test_auto_resume():
    """
    Verify loading logic.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CheckpointManager(tmpdir, {})
        model = MockModel()
        optimizer = torch.optim.Adam(model.parameters())
        
        manager.save(model, optimizer, {"loss": 0.1}, epoch=5, step=100)
        last_path = os.path.join(tmpdir, "checkpoints", "last.ckpt")
        
        # New manager/model
        new_model = MockModel()
        new_optimizer = torch.optim.Adam(new_model.parameters())
        state = manager.load(new_model, last_path, new_optimizer)
        
        assert state["epoch"] == 5
        assert state["step"] == 100
