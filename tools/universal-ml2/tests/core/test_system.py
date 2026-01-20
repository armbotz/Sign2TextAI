import pytest
import os
import sys
import gc
from unittest.mock import patch, MagicMock

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.core.system import System

def test_set_high_priority_windows():
    """Test setting high priority on Windows (mocked)."""
    with patch("platform.system", return_value="Windows"):
        with patch("ctypes.windll.kernel32") as mock_kernel32:
             # Assume GetCurrentProcess returns a handle (e.g., -1)
             mock_kernel32.GetCurrentProcess.return_value = -1
             
             System.set_high_priority()
             
             # HIGH_PRIORITY_CLASS = 0x00000080
             mock_kernel32.SetPriorityClass.assert_called_with(-1, 0x00000080)

def test_set_high_priority_linux():
    """Test that it does nothing on Linux."""
    with patch("platform.system", return_value="Linux"):
        with patch("ctypes.windll.kernel32") as mock_kernel32:
             System.set_high_priority()
             mock_kernel32.SetPriorityClass.assert_not_called()

def test_gc_collect():
    """Test explicit garbage collection."""
    with patch("gc.collect") as mock_gc:
        System.gc_collect()
        mock_gc.assert_called_once()
