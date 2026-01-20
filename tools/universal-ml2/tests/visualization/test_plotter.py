import pytest
import matplotlib
matplotlib.use('Agg') # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import os
import sys
from unittest.mock import MagicMock, patch

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.visualization.plotter import SkeletonPlotter

def test_plotter_generate():
    """Test generating a figure."""
    # (Vertices=10, Channels=2)
    frame = np.random.randn(10, 2)
    plotter = SkeletonPlotter()
    
    fig = plotter.plot_frame(frame)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)

def test_plotter_unscale():
    """Test inverse transform during plotting."""
    # Data is 2.0. Mean is 1.0, Std is 0.5.
    # Original = (Val * Std) + Mean = (2.0 * 0.5) + 1.0 = 2.0
    frame = np.full((10, 2), 2.0)
    mean = np.full((2,), 1.0)
    std = np.full((2,), 0.5)
    
    plotter = SkeletonPlotter(mean=mean, std=std)
    
    # We can't easily inspect the plot content, but we can verify the method
    # _unscale returns correct values if we expose it or mock it.
    
    unscaled = plotter._unscale(frame)
    assert np.allclose(unscaled, 2.0)
