import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

class MemoryVisualizer:
    def __init__(self):
        self.frames = []

    def draw(self, frame: np.ndarray, landmarks: Dict[str, Any]):
        """
        Draws landmarks on the frame and buffers it.
        Note: Modifies frame in-place, so we copy if we want to keep original (but here we just want the viz).
        """
        # Create a copy to avoid modifying the original frame used for inference (though inference is usually done by then)
        viz_frame = frame.copy()
        
        height, width = viz_frame.shape[:2]

        def draw_points(lms, color, radius):
            if lms:
                for lm in lms:
                    x = int(lm['x'] * width)
                    y = int(lm['y'] * height)
                    cv2.circle(viz_frame, (x, y), radius, color, -1)

        # Draw Pose (Green)
        if 'pose' in landmarks:
            draw_points(landmarks['pose'], (0, 255, 0), 2)
        
        # Draw Face (White, smaller)
        if 'face' in landmarks:
            draw_points(landmarks['face'], (255, 255, 255), 1)
            
        # Draw Hands (Red)
        if 'left_hand' in landmarks:
            draw_points(landmarks['left_hand'], (0, 0, 255), 3)
        if 'right_hand' in landmarks:
            draw_points(landmarks['right_hand'], (0, 0, 255), 3)

        self.frames.append(viz_frame)

    def save(self, output_path: Path, fps: float = 30.0):
        """Writes buffered frames to video file."""
        if not self.frames:
            return

        height, width = self.frames[0].shape[:2]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Use mp4v codec
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        for frame in self.frames:
            out.write(frame)

        out.release()
        self.frames = [] # Clear memory
