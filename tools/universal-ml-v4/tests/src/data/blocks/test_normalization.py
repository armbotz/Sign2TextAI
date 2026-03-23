import pytest
import torch
from src.data.blocks.normalization import WelfordScalerBlock

def test_normalization_accuracy():
    """
    Feed [1, 2, 3]. Check if final mean is 2 and std matches.
    Expect: Mean/Std match calculation.
    """
    config = {"feature_dim": 1, "mode": "train"}
    block = WelfordScalerBlock(config)
    
    # Process one by one
    block.process(torch.tensor([1.0]))
    block.process(torch.tensor([2.0]))
    out = block.process(torch.tensor([3.0]))
    
    state = block.get_state()
    assert torch.allclose(state["mean"], torch.tensor([2.0]))
    # For [1, 2, 3], biased std is sqrt(2/3)
    expected_std = torch.sqrt(torch.tensor([2.0 / 3.0]))
    assert torch.allclose(state["std"], expected_std)
    assert state["count"] == 3

def test_state_persistence():
    """
    Save state, create new block, load state.
    Expect: New block normalizes exactly like the old one.
    """
    block1 = WelfordScalerBlock({"feature_dim": 2, "mode": "train"})
    block1.process(torch.randn(10, 2))
    
    state = block1.get_state()
    
    block2 = WelfordScalerBlock({"feature_dim": 2, "mode": "eval"})
    block2.load_state(state)
    
    # IMPORTANT: Set block1 to eval mode so its stats don't change during comparison
    block1.mode = "eval"
    
    test_data = torch.randn(5, 2)
    out1 = block1.process(test_data)
    out2 = block2.process(test_data)
    assert torch.allclose(out1, out2)
