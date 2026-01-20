import pytest
import matplotlib
matplotlib.use('Agg')
import numpy as np
import os
import sys
from unittest.mock import MagicMock, patch

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.visualization.gif_maker import GifMaker

def test_gif_maker(tmp_path):
    """Test GIF generation."""
    # Mock SkeletonPlotter to avoid matplotlib overhead/headless issues in basic test?
    # Or just run it. Matplotlib agg backend is standard.
    
    # (Time=5, Vertices=10, Channels=2)
    sequence = np.random.randn(5, 10, 2)
    save_path = tmp_path / "test.gif"
    
    maker = GifMaker()
    # We patch the plotter to return dummy figures or rely on real one.
    # Real one is safer integration test.
    
    maker.make_gif(sequence, str(save_path))
    
    assert save_path.exists()
    assert save_path.stat().st_size > 0
