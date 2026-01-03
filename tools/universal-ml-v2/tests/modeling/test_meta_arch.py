import torch
import pytest
from src.modeling.meta_arch import SequentialMetaModel
# Import atomic to ensure registration
import src.modeling.layers.atomic

def test_sequential_meta_model():
    # Define a simple MLP config
    config = [
        {"type": "flatten"},
        {"type": "linear", "in_features": 10, "out_features": 5},
        {"type": "relu"},
        {"type": "linear", "in_features": 5, "out_features": 1}
    ]
    
    model = SequentialMetaModel(config)
    
    # Input: (Batch, 10)
    x = torch.randn(2, 10)
    out_dict = model(x)
    
    assert "out" in out_dict
    assert out_dict["out"].shape == (2, 1)

def test_sequential_meta_model_error():
    config = [{"no_type": "oops"}]
    with pytest.raises(ValueError):
        SequentialMetaModel(config)
