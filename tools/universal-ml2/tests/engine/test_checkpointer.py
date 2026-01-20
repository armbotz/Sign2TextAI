import pytest
import torch
import torch.nn as nn
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.engine.checkpointer import Checkpointer

def test_checkpointer_save_load(tmp_path):
    """Test saving and loading state."""
    model = nn.Linear(10, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    
    # Init Checkpointer
    ckpt = Checkpointer(model, optimizer, save_dir=str(tmp_path))
    
    # Save step 10
    ckpt.save(step=10, epoch=1, metric=0.5)
    
    assert (tmp_path / "checkpoint_step_10.pt").exists()
    assert (tmp_path / "last.pt").exists()
    
    # Change model weights
    with torch.no_grad():
        model.weight.fill_(1.0)
        
    # Load back
    ckpt.load(str(tmp_path / "checkpoint_step_10.pt"))
    
    # Check weights restored (random init is not 1.0)
    assert not torch.allclose(model.weight, torch.tensor(1.0))
