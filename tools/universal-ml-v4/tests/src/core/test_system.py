import pytest
from unittest.mock import patch, MagicMock
from src.core.system import set_high_priority, clear_gpu_memory

def test_priority_check():
    """
    Call set_high_priority.
    Expect: No crash on Windows. Log warning on Linux.
    """
    # Mock psutil
    with patch("psutil.Process") as mock_process:
        mock_p = MagicMock()
        mock_process.return_value = mock_p
        
        # Test Windows logic
        with patch("platform.system", return_value="Windows"):
            set_high_priority()
            # Should set nice to HIGH
            assert mock_p.nice.called
        
        # Test Linux logic
        mock_p.reset_mock()
        with patch("platform.system", return_value="Linux"):
            set_high_priority()
            # Should NOT set nice (requires root usually, we just print warning)
            assert not mock_p.nice.called

def test_clear_gpu_memory():
    """
    Test clear_gpu_memory calls torch.cuda.empty_cache and gc.collect
    """
    with patch("src.core.system.torch") as mock_torch, \
         patch("src.core.system.gc.collect") as mock_gc:
        
        mock_torch.cuda.is_available.return_value = True
        clear_gpu_memory()
        
        mock_torch.cuda.empty_cache.assert_called_once()
        mock_gc.assert_called_once()

def test_worker_init():
    """
    Verify seed setting.
    """
    from src.core.system import worker_init_fn
    import numpy as np
    import random
    
    with patch("src.core.system.torch") as mock_torch:
        mock_torch.initial_seed.return_value = 1000
        worker_init_fn(42)
        # Check if seeds were set
        mock_torch.manual_seed.assert_called_once()
        # Seed should be (1000 + 42) % 2**32 = 1042
        args, _ = mock_torch.manual_seed.call_args
        assert args[0] == 1042

def test_vram_calibration():
    """
    Mock model and loader. Verify binary search logic.
    """
    from src.core.system import calibrate_batch_size
    
    mock_model = MagicMock()
    mock_loader = MagicMock()
    
    # Mock try_batch to fail if batch_size > 32
    def side_effect(model, loader, device, batch_size):
        if batch_size > 32:
            return False
        return True
    
    with patch("src.core.system._try_batch_size", side_effect=side_effect):
        # We start searching from 1 to 128
        optimal = calibrate_batch_size(mock_model, mock_loader, "cpu", max_search=128)
        assert optimal == 32
