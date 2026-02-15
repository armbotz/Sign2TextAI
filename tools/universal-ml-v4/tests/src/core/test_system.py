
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
    with patch("torch.cuda.empty_cache") as mock_empty_cache, \
         patch("gc.collect") as mock_gc:
        clear_gpu_memory()
        mock_empty_cache.assert_called_once()
        mock_gc.assert_called_once()
