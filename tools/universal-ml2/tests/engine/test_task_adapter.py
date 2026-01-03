import pytest
import torch
import torch.nn as nn
import os
import sys
from unittest.mock import MagicMock

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.engine.task_adapter import TaskAdapter

class MockModel(nn.Module):
    def forward(self, x):
        return x

def test_task_adapter_forward():
    """Test extracting inputs for the model."""
    adapter = TaskAdapter(input_keys=["image", "mask"], output_keys=["logits"])
    
    batch = {
        "image": torch.randn(2, 3, 32, 32),
        "mask": torch.randn(2, 32, 32),
        "label": torch.tensor([0, 1]) # Should be ignored by forward
    }
    
    # Adapter should extract args or kwargs for model
    # Here we assume it returns a dict or tuple? 
    # The plan says "Extracts specific keys". 
    # Ideally it prepares `model_inputs` dict.
    
    model_inputs = adapter.prepare_inputs(batch)
    assert "image" in model_inputs
    assert "mask" in model_inputs
    assert "label" not in model_inputs

def test_task_adapter_loss():
    """Test encapsulated loss computation."""
    # Adapter with a defined criterion
    criterion = nn.CrossEntropyLoss()
    adapter = TaskAdapter(input_keys=["x"], target_keys=["y"], loss_fn=criterion)
    
    # Model Output
    logits = torch.randn(2, 10)
    # Batch with targets
    batch = {"y": torch.tensor([0, 9])}
    
    loss = adapter.compute_loss(logits, batch)
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0

def test_task_adapter_decode():
    """Test decoding logic (Mocking a simple greedy decode)."""
    # Custom decode function
    def greedy_decode(logits):
        return torch.argmax(logits, dim=-1)
        
    adapter = TaskAdapter(decode_fn=greedy_decode)
    logits = torch.randn(2, 5)
    decoded = adapter.decode(logits)
    
    assert decoded.shape == (2,)
