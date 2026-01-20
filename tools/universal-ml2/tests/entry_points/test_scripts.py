import pytest
import sys
import os
import importlib
from unittest.mock import patch, MagicMock
import torch

# Ensure project root is in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))

def test_train_script_importable():
    """Verify scripts/train.py can be imported (catches ImportError)."""
    try:
        import scripts.train
        importlib.reload(scripts.train)
    except ImportError as e:
        pytest.fail(f"Could not import scripts.train: {e}")

def test_sweep_script_importable():
    """Verify scripts/sweep.py can be imported."""
    try:
        import scripts.sweep
        importlib.reload(scripts.sweep)
    except ImportError as e:
        pytest.fail(f"Could not import scripts.sweep: {e}")

def test_train_main_runs_dry():
    """
    Mock run of train main to ensure arg parsing works.
    We mock everything heavy (Runner, Builder).
    """
    import scripts.train
    
    # Mock Args
    test_args = ["scripts/train.py", "--config", "config/defaults/asl_v2_default.yaml"]
    
    with patch.object(sys, 'argv', test_args):
        with patch('scripts.train.DeepLearningRunner') as MockRunner:
            with patch('scripts.train.build_model') as MockBuilder:
                with patch('scripts.train.ParquetDataset') as MockDataset:
                    with patch('scripts.train.torch.utils.data.DataLoader') as MockLoader:
                         
                        # Mock return of mapper/builder
                        # Optimizer expects iterable of Tensors
                        p = MagicMock(spec=torch.Tensor)
                        MockBuilder.return_value.parameters.return_value = iter([p])
                        pass
                        # Prevent actual execution
                        scripts.train.main()
                        
                        MockBuilder.assert_called()
                        MockRunner.assert_called()
                        MockRunner.return_value.fit.assert_called()
