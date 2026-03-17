import pytest
import torch
from src.data.adapters.runtime import RuntimeDataAdapter
from src.data.tokenizer import TokenizerWrapper
from src.data.scaler import WelfordScaler
from src.data.augmentation.geometric import GeometricAugmentation

@pytest.fixture
def tokenizer():
    return TokenizerWrapper("hf-internal-testing/tiny-random-gpt2")

@pytest.fixture
def scaler():
    s = WelfordScaler(dim=3)
    # Fit with some dummy data
    s.partial_fit(torch.randn(10, 3))
    return s

def test_map_row_clean(tokenizer, scaler):
    """
    Input row. No augmentations.
    Expect: Output keypoints match scaled input.
    """
    adapter = RuntimeDataAdapter(tokenizer=tokenizer, scaler=scaler)
    
    # Input shape (T, V, C)
    raw_kp = torch.randn(5, 10, 3)
    row = {"keypoints": raw_kp, "text": "hello"}
    
    output = adapter.get_item(row)
    
    assert "keypoints" in output
    assert "tokens" in output
    assert output["text"] == "hello"
    
    # Check scaling was applied
    expected_kp = scaler.transform(raw_kp)
    assert torch.allclose(output["keypoints"], expected_kp)
    
    # Check tokenization
    expected_tokens = tokenizer.encode("hello")
    assert output["tokens"].tolist() == expected_tokens

def test_map_row_with_aug(tokenizer, scaler):
    """
    Input row. Adapter has GeometricAugmentation.
    Expect: Output keypoints are transformed.
    """
    # Force a large scale in augmentation so it's obviously different from just scaler
    geo_aug = GeometricAugmentation({"scale_range": (2.0, 2.0)})
    adapter = RuntimeDataAdapter(
        tokenizer=tokenizer, 
        scaler=scaler, 
        augmentations=[geo_aug]
    )
    
    # Input shape (T, V, C)
    raw_kp = torch.ones(5, 10, 3)
    row = {"keypoints": raw_kp, "text": "test"}
    
    output = adapter.get_item(row)
    
    # Normalized then scaled by 2
    scaled_base = scaler.transform(raw_kp)
    expected = scaled_base * 2.0
    
    assert torch.allclose(output["keypoints"], expected)

def test_no_dependencies():
    """
    Ensure adapter works even if tokenizer/scaler are None.
    """
    adapter = RuntimeDataAdapter()
    raw_kp = torch.randn(5, 10, 3)
    row = {"keypoints": raw_kp, "text": "none"}
    
    output = adapter.get_item(row)
    assert torch.allclose(output["keypoints"], raw_kp)
    assert output["tokens"].tolist() == []
