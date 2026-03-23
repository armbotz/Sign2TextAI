import pytest
from src.data.loader import StitchingSampler

def test_stitching_odd_length():
    """
    Dataset size 3. Stitching enabled.
    """
    # Force stitching with prob 1.0
    sampler = StitchingSampler(dataset_len=3, stitch_prob=1.0, shuffle=False)
    
    indices = list(sampler)
    # Expected: (0, 1) then 2
    assert len(indices) == 2
    assert indices[0] == (0, 1)
    assert indices[1] == 2
