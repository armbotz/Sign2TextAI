import pytest
import os
import sys
import torch
import torch.distributed as dist
from unittest.mock import patch, MagicMock

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.core.distributed import Dist

def test_is_main_process_no_dist():
    """Test is_main_process when distributed is not initialized."""
    with patch("torch.distributed.is_available", return_value=False):
        assert Dist.is_main_process() is True

    with patch("torch.distributed.is_available", return_value=True):
        with patch("torch.distributed.is_initialized", return_value=False):
            assert Dist.is_main_process() is True

def test_is_main_process_rank0():
    """Test with rank 0."""
    with patch("torch.distributed.is_available", return_value=True):
        with patch("torch.distributed.is_initialized", return_value=True):
            with patch("torch.distributed.get_rank", return_value=0):
                assert Dist.is_main_process() is True

def test_is_main_process_rank1():
    """Test with rank 1."""
    with patch("torch.distributed.is_available", return_value=True):
        with patch("torch.distributed.is_initialized", return_value=True):
            with patch("torch.distributed.get_rank", return_value=1):
                assert Dist.is_main_process() is False

def test_reduce_dict():
    """Test reducing a dictionary of metrics."""
    input_dict = {"loss": 1.0, "acc": 0.5}
    
    # Mock all_reduce to simulate 2 GPUs
    # On avg, if every process has same value (simplification for test), output is same
    # Just verify calls
    with patch("torch.distributed.is_available", return_value=True):
        with patch("torch.distributed.is_initialized", return_value=True):
             with patch("torch.distributed.get_world_size", return_value=2):
                  with patch("torch.distributed.all_reduce") as mock_all_reduce:
                       
                       # Simulate all_reduce summing 2 ranks (1.0 + 1.0 = 2.0)
                       def side_effect(tensor, *args, **kwargs):
                           tensor.mul_(2) 
                           
                       mock_all_reduce.side_effect = side_effect

                       result = Dist.reduce_dict(input_dict)
                       
                       assert result["loss"] == 1.0 
                       assert mock_all_reduce.call_count == 1 # reducing all values in one go via stack
