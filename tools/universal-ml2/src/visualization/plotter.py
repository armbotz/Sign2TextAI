import matplotlib.pyplot as plt
import numpy as np
from typing import Optional

class SkeletonPlotter:
    """
    Plots 2D/3D skeletons.
    """
    def __init__(self, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None):
        self.mean = mean if mean is not None else 0.0
        self.std = std if std is not None else 1.0

    def _unscale(self, data):
        return (data * self.std) + self.mean

    def plot_frame(self, frame: np.ndarray, ax=None):
        """
        frame: (V, C) or (V, 3) or (V, 2)
        """
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111)
        else:
            fig = ax.figure

        data = self._unscale(frame)
        
        # Simple scatter plot of joints
        x = data[:, 0]
        y = data[:, 1]
        
        ax.scatter(x, y)
        
        # Ensure aspect ratio
        ax.set_aspect('equal')
        return fig
