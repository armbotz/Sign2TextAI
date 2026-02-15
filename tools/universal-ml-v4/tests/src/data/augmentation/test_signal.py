import torch
from src.data.augmentation.signal import SignalAugmentation

def test_add_noise():
    """
    Pass zero tensor with noise_std=0.1.
    Expect: Output tensor is non-zero.
    """
    config = {"noise_std": 0.1}
    aug = SignalAugmentation(config)
    sample = torch.zeros(10, 86, 3)
    output = aug(sample)
    assert not torch.allclose(sample, output)
    assert torch.any(output != 0)

def test_masking_statistics():
    """
    Run with mask_prob=0.5 on large tensor.
    Expect: Approximately 50% of values are zeroed (within statistical margin).
    """
    config = {"mask_prob": 0.5}
    aug = SignalAugmentation(config)
    # Large tensor to check statistics (B, T, V, C)
    # We use many joints and frames to get a good average
    sample = torch.ones(1, 100, 100, 3)
    output = aug(sample)
    
    # Count zeros in the first channel
    num_elements = output.shape[1] * output.shape[2]
    num_zeros = (output[0, :, :, 0] == 0).sum().item()
    
    ratio = num_zeros / num_elements
    # Allow some margin for randomness
    assert 0.4 < ratio < 0.6

def test_no_signal_aug():
    config = {"noise_std": 0.0, "mask_prob": 0.0}
    aug = SignalAugmentation(config)
    sample = torch.randn(10, 86, 3)
    output = aug(sample)
    assert torch.allclose(sample, output)
