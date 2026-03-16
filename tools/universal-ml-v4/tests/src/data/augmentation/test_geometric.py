import torch
from src.data.augmentation.geometric import GeometricAugmentation

def test_batch_diversity():
    """
    Pass batch of 2 identical samples. Apply augmentation.
    Expect: Outputs are different (different random seeds per item).
    """
    config = {"rotation_range": 30.0, "scale_range": (0.8, 1.2)}
    aug = GeometricAugmentation(config)
    
    # Batch of 2 identical samples (non-zero so scaling/rotation has effect)
    sample = torch.ones(10, 86, 3)
    batch = torch.stack([sample, sample], dim=0)
    
    output = aug(batch)
    
    assert output.shape == batch.shape
    # They should be different because of random params per sample in the batch
    assert not torch.allclose(output[0], output[1])

def test_no_aug():
    """
    Verify that with zero ranges, the output matches the input.
    """
    config = {"rotation_range": 0.0, "scale_range": 0.0}
    aug = GeometricAugmentation(config)
    sample = torch.randn(10, 86, 3)
    output = aug(sample)
    assert torch.allclose(sample, output)

def test_scaling_only():
    config = {"scale_range": (2.0, 2.0)} # Force scale by 2
    aug = GeometricAugmentation(config)
    sample = torch.ones(1, 1, 3)
    output = aug(sample)
    assert torch.allclose(output, torch.tensor([2.0, 2.0, 2.0]))
