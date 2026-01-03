import pytest
import torch
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.evaluation.metrics import BLEU, RMSE
from src.evaluation.dispatcher import MetricDispatcher

def test_rmse_metric():
    """Test Root Mean Squared Error."""
    rmse = RMSE()
    
    preds = torch.tensor([[1.0], [2.0]])
    targets = torch.tensor([[1.0], [3.0]])
    
    # Error: 0, 1. SqError: 0, 1. Mean: 0.5. Root: 0.707
    rmse.update(preds, targets)
    score = rmse.compute()
    
    assert score == pytest.approx(0.707, abs=1e-3)

def test_dispatcher():
    """Test Aggregation."""
    rmse = RMSE()
    dispatcher = MetricDispatcher([rmse])
    
    preds = torch.tensor([[1.0], [2.0]])
    targets = torch.tensor([[1.0], [3.0]])
    
    dispatcher.update(preds, targets)
    results = dispatcher.compute()
    
    assert "rmse" in results
    assert results["rmse"] == pytest.approx(0.707, abs=1e-3)
