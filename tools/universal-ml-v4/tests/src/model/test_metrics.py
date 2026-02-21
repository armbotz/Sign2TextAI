import pytest
import torch
from src.model.metrics import Accuracy, TopKAccuracy, MetricManager

def test_accuracy_calculation():
    """
    Update with 2 correct, 2 incorrect. Compute.
    Expect: Return 0.5.
    """
    acc = Accuracy()
    # preds: (4, 3) - 4 samples, 3 classes
    preds = torch.tensor([
        [1.0, 0.0, 0.0], # Argmax 0, correct
        [0.0, 1.0, 0.0], # Argmax 1, correct
        [1.0, 0.0, 0.0], # Argmax 0, incorrect
        [1.0, 0.0, 0.0], # Argmax 0, incorrect
    ])
    targets = torch.tensor([0, 1, 1, 2])
    
    acc.update(preds, targets)
    val = acc.compute()
    assert val == pytest.approx(0.5)

def test_top_k_accuracy():
    """
    Check if target is in top 2.
    """
    metric = TopKAccuracy({"k": 2})
    # Target 2 is at index 2 (prob 0.2), top 2 are indices 0, 1
    preds = torch.tensor([
        [0.5, 0.3, 0.2] # Top 2: [0, 1]. Target 2: NO
    ])
    targets = torch.tensor([2])
    metric.update(preds, targets)
    assert metric.compute() == 0.0
    
    metric.reset()
    # Target 1 is at index 1 (prob 0.3), top 2 are indices 0, 1
    preds = torch.tensor([
        [0.5, 0.3, 0.2] # Top 2: [0, 1]. Target 1: YES
    ])
    targets = torch.tensor([1])
    metric.update(preds, targets)
    assert metric.compute() == 1.0

def test_metric_manager():
    config = [{"type": "Accuracy"}]
    manager = MetricManager(config)
    
    preds = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([0, 1])
    
    manager.update(preds, targets)
    results = manager.compute()
    
    assert "Accuracy" in results
    assert results["Accuracy"] == pytest.approx(1.0)
