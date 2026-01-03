import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
from .plotter import SkeletonPlotter

class GifMaker:
    def __init__(self, plotter=None):
        self.plotter = plotter or SkeletonPlotter()

    def make_gif(self, sequence: np.ndarray, save_path: str, fps: int = 30):
        """
        sequence: (T, V, C)
        """
        fig = plt.figure()
        ax = fig.add_subplot(111)
        
        # Get bounds
        # Simple heuristic or dynamic
        
        def update(frame_idx):
            ax.clear()
            frame = sequence[frame_idx]
            self.plotter.plot_frame(frame, ax=ax)
            ax.set_title(f"Frame {frame_idx}")
            
        ani = animation.FuncAnimation(fig, update, frames=len(sequence), interval=1000/fps)
        
        # Save
        # Requires Pillow or ffmpeg
        ani.save(save_path, writer='pillow', fps=fps)
        plt.close(fig)
