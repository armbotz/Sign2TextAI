import cv2
import numpy as np
import imageio
from typing import List, Optional

class GIFMaker:
    """
    Compiles a sequence of images into an animated GIF, with optional text overlay.
    """
    def __init__(self):
        """
        Stateless utility.
        """
        pass

    def create_gif(self, frames: List[np.ndarray], output_path: str, fps: int = 10, text: Optional[str] = None):
        """
        1. If text provided, draw it on top-left of every frame using OpenCV.
        2. Save frames as GIF.
        """
        if not frames:
            return

        processed_frames = []
        for frame in frames:
            # Clone to avoid modifying original frames
            f = frame.copy()
            
            if text:
                # Add text overlay
                font = cv2.FONT_HERSHEY_SIMPLEX
                position = (10, 30)
                font_scale = 0.8
                color = (255, 255, 255) # White
                thickness = 2
                
                # Draw black background for text to make it readable
                cv2.putText(f, text, position, font, font_scale, (0, 0, 0), thickness + 2)
                cv2.putText(f, text, position, font, font_scale, color, thickness)
            
            # imageio expects RGB, OpenCV uses BGR
            f_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            processed_frames.append(f_rgb)

        # Save as GIF
        duration = 1000 // fps # duration per frame in ms
        imageio.mimsave(output_path, processed_frames, duration=duration, loop=0)
