import pytest
import torch
from src.model.metrics import Accuracy, MetricManager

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

def test_metric_manager():
    config = [{"type": "Accuracy"}]
    manager = MetricManager(config)
    
    preds = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([0, 1])
    
    manager.update(preds, targets)
    results = manager.compute()
    
    assert "Accuracy" in results
    assert results["Accuracy"] == pytest.approx(1.0)
