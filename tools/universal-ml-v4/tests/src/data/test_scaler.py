import pytest
import torch
from src.data.scaler import WelfordScaler

def test_transform_before_fit():
    """
    Call transform immediately after init.
    Expect: Raise RuntimeError.
    """
    scaler = WelfordScaler(dim=3)
    with pytest.raises(RuntimeError):
        scaler.transform(torch.randn(1, 3))

def test_normalization_accuracy():
    """
    Feed [1, 2, 3]. Check if final mean is 2 and std matches.
    """
    scaler = WelfordScaler(dim=1)
    data = torch.tensor([1.0, 2.0, 3.0])
    scaler.partial_fit(data)
    
    assert torch.allclose(scaler.mean, torch.tensor([2.0]))
    
    # Standard deviation for [1, 2, 3] with biased variance is sqrt(2/3)
    # var = ((1-2)^2 + (2-2)^2 + (3-2)^2) / 3 = (1 + 0 + 1) / 3 = 2/3
    std = torch.sqrt(torch.tensor([2.0 / 3.0]))
    
    normalized = scaler.transform(torch.tensor([1.0, 2.0, 3.0]))
    expected = torch.tensor([-1.0, 0.0, 1.0]) / std
    assert torch.allclose(normalized, expected)

def test_constant_value_handling():
    """
    Fit on [5, 5, 5] (Variance=0). Transform [5].
    Expect: Result is 0 (or close), no NaN/Inf.
    """
    scaler = WelfordScaler(dim=1)
    scaler.partial_fit(torch.tensor([5.0, 5.0, 5.0]))
    
    # Variance is 0, std is 0
    assert scaler.m2 == 0
    
    transformed = scaler.transform(torch.tensor([5.0]))
    assert transformed.item() == 0.0
    assert not torch.isnan(transformed)
    assert not torch.isinf(transformed)

def test_vectorized_fit():
    """
    Test fitting with a batch of data.
    """
    dim = 4
    scaler = WelfordScaler(dim=dim)
    data = torch.randn(100, dim)
    scaler.partial_fit(data)
    
    assert torch.allclose(scaler.mean, torch.mean(data, dim=0), atol=1e-5)
    
    # Test m2
    expected_m2 = torch.sum((data - torch.mean(data, dim=0))**2, dim=0)
    assert torch.allclose(scaler.m2, expected_m2, atol=1e-4)

def test_state_persistence():
    """
    Save state, create new block, load state.
    Expect: New block normalizes exactly like the old one.
    """
    scaler = WelfordScaler(dim=2)
    data = torch.randn(10, 2)
    scaler.partial_fit(data)
    
    state = scaler.get_state()
    
    new_scaler = WelfordScaler(dim=2)
    new_scaler.load_state(state)
    
    test_data = torch.randn(5, 2)
    assert torch.allclose(scaler.transform(test_data), new_scaler.transform(test_data))
