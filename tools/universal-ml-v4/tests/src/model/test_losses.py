import pytest
import torch
import torch.nn as nn
from src.model.losses import LossFactory, CompositeLoss

def test_create_single():
    loss = LossFactory.create("MSE")
    assert isinstance(loss, nn.MSELoss)

def test_create_composite():
    """
    Config: [{type: MSE, weight: 0.5}, {type: MSE, weight: 0.5}].
    """
    config = [
        {"type": "MSE", "weight": 0.5},
        {"type": "MSE", "weight": 0.5}
    ]
    loss_fn = LossFactory.create(config)
    assert isinstance(loss_fn, CompositeLoss)
    
    preds = torch.tensor([1.0, 2.0])
    targets = torch.tensor([0.0, 0.0])
    # MSE = (1^2 + 2^2) / 2 = 2.5
    # Composite = 0.5 * 2.5 + 0.5 * 2.5 = 2.5
    val = loss_fn(preds, targets)
    assert val.item() == 2.5
