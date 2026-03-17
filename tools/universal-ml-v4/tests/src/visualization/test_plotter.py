import pytest
import torch
import numpy as np
from src.visualization.plotter import PosePlotter

def test_denormalization_logic():
    """
    Input point (0.0, 0.0) with canvas 100x100.
    Expect: Plots at pixel (50, 50).
    """
    plotter = PosePlotter({"resolution": (100, 100)})
    # (Node, Channels) -> (1, 2)
    kp = np.array([[0.0, 0.0]])
    pixels = plotter._denormalize(kp, (100, 100))
    
    assert pixels[0, 0] == 50.0 # x
    assert pixels[0, 1] == 50.0 # y
    
    # Check bounds
    kp_bounds = np.array([[-1.0, -1.0], [1.0, 1.0]])
    pixels_bounds = plotter._denormalize(kp_bounds, (100, 100))
    assert pixels_bounds[0, 0] == 0.0
    assert pixels_bounds[1, 0] == 100.0

def test_draw_with_threshold():
    """
    Pass keypoints where half have visibility 0.0.
    Expect: Only high-confidence points are drawn.
    """
    plotter = PosePlotter({"resolution": (100, 100), "confidence_threshold": 0.5})
    # 2 points: one visible, one not. (x, y, z, v)
    kp = torch.tensor([
        [0.0, 0.0, 0.0, 1.0],  # Center, visible
        [0.5, 0.5, 0.0, 0.0]   # Offset, hidden
    ])
    
    canvas = plotter.draw_pose(kp)
    
    # Center (50, 50) should have the dot color (Green: 0, 255, 0)
    # OpenCV uses (B, G, R)
    assert np.any(canvas[50, 50] == [0, 255, 0])
    
    # Offset (75, 75) should be black (0, 0, 0)
    assert np.all(canvas[75, 75] == [0, 0, 0])

def test_draw_connections():
    # Connect 0 to 1
    plotter = PosePlotter({
        "connections": [(0, 1)],
        "resolution": (100, 100)
    })
    # Two points at -1, -1 and 1, 1 (corners)
    kp = torch.tensor([
        [-1.0, -1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0]
    ])
    canvas = plotter.draw_pose(kp)
    
    # Corners should be colored
    assert np.any(canvas[0, 0] != 0)
    assert np.any(canvas[99, 99] != 0)
    # Middle of the line (50, 50) should be colored (White: 255, 255, 255)
    assert np.any(canvas[50, 50] == [255, 255, 255])
