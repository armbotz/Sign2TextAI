import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, call
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.engine.runners.deep_learning import DeepLearningRunner

class MockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        return x * self.p

def test_gradient_accumulation():
    """Test optimizer steps vs batch steps."""
    model = MockModel()
    optimizer = MagicMock()
    
    # Effective BS=4, Physical BS=1 -> Accum=4
    # Effective BS=4, Physical BS=1 -> Accum=4
    runner = DeepLearningRunner(
        model=model, optimizer=optimizer,
        scheduler=None, checkpointer=None,
        effective_batch_size=4, max_physical_batch_size=4, # batch_size default is 8, so use 1 explicitly
        batch_size=1,
        device=torch.device("cpu") # Force CPU for tests
    )
    
    # Simulate 4 batches
    # We call train_step directly or mock the epoch loop?
    # Testing `_run_batch` logic is better to isolate.
    
    # Mock dataloader yields
    batch = {"x": torch.randn(1)}
    
    # State setup
    runner.optimizer.step.reset_mock()
    runner.optimizer.zero_grad.reset_mock()
    
    # Batch 0 (Accum 0)
    runner.global_step = 0
    runner._run_batch(batch, batch_idx=0)
    optimizer.step.assert_not_called()
    
    # Batch 1 (Accum 1)
    runner._run_batch(batch, batch_idx=1)
    optimizer.step.assert_not_called()
    
    # Batch 2 (Accum 2)
    runner._run_batch(batch, batch_idx=2)
    optimizer.step.assert_not_called()
    
    # Batch 3 (Accum 3 -> Step!)
    runner._run_batch(batch, batch_idx=3)
    optimizer.step.assert_called_once()
    
def test_oom_recovery():
    """Test handling OOM error."""
    model = MockModel()
    optimizer = MagicMock()
    
    # OOM Test needs to allow "cuda" attempt if we want to test OOM, but our logic traps OOM.
    # Logic: _run_batch calls to_device(). If we use CPU, OOM won't happen naturally.
    # But we Mock side_effect. So device doesn't matter for the ERROR, but matters for tensor compatibility.
    # Runner will try to move 'batch' to self.device.
    # If self.device is 'cpu', tensors stay on cpu.
    # MockAdapter returns CPU tensors.
    # All good.
    runner = DeepLearningRunner(model, optimizer, batch_size=8, device=torch.device("cpu"))
    
    # Mock model forward to raise OOM once
    # We need to patch runner.model.forward or the task adapter?
    # runner._run_batch calls adapter -> model.
    # Let's mock adapter.
    
    mock_adapter = MagicMock()
    # Side effect: First call raises OOM, second call returns output
    mock_adapter.compute_loss.side_effect = [
        torch.cuda.OutOfMemoryError("OOM"),
        torch.tensor(0.1) 
    ]
    # Configure prepare_inputs to return valid input for MockModel
    mock_adapter.prepare_inputs.return_value = {"x": torch.randn(8)}
    
    runner.task_adapter = mock_adapter
    
    batch = {"x": torch.randn(8)}
    
    # Run
    # Should catch OOM, reduce batch size, and retry?
    # The actual implementation of `_run_batch_with_retry` is complex.
    # For this test, verifying it returns without crashing and calls empty_cache is enough?
    
    # Currently implementation plan says: "Catches OOM, reduces batch size, retries".
    # Let's assume `run_epoch` handles this.
    # Mock internal `_run_batch` to fail?
    
    # Easier: Call `_run_batch_safe(batch)`.
    
    # If using CPU, torch.cuda.OutOfMemoryError might not be raised naturally.
    # We rely on the mock side_effect.
    
    # safe run should catch the error and return None
    res = runner._run_batch_safe(batch)
    assert res is None
    
    # Check if we reduced batch size?
    # runner.batch_size was 8. Should be 4
    assert runner.batch_size == 4
    assert runner.accum_steps == runner.effective_batch_size // runner.batch_size

def test_calibration():
    """Test VRAM binary search."""
    runner = DeepLearningRunner(MagicMock(), MagicMock())
    
    # Mock `_check_vram(batch_size)` method if we implement it like that.
    # Assume 16 crashes, 8 works.
    runner._try_batch_size = MagicMock(side_effect=lambda bs: bs <= 8)
    
    max_bs = runner.calibrate_batch_size(max_possible=32)
    
    assert max_bs == 8
