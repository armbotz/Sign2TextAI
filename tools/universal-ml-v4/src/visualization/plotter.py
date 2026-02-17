import cv2
import numpy as np
import torch
from typing import Dict, Any, List, Tuple, Optional

class PosePlotter:
    """
    Handles drawing of skeletal keypoints on images/canvases. 
    Supports confidence thresholding, color coding, and coordinate denormalization.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Config: `connections` (skeleton), `colors` (left/right hand), 
        `confidence_threshold` (float), `resolution` (h, w).
        """
        self.config = config or {}
        self.connections = self.config.get("connections", [])
        self.colors = self.config.get("colors", {})
        self.confidence_threshold = self.config.get("confidence_threshold", 0.5)
        self.resolution = self.config.get("resolution", (512, 512)) # (height, width)
        
        # Default colors
        self.default_dot_color = (0, 255, 0) # Green
        self.default_line_color = (255, 255, 255) # White

    def draw_pose(self, keypoints: torch.Tensor, canvas: Optional[np.ndarray] = None) -> np.ndarray:
        """
        1. If canvas is None, create black canvas using resolution.
        2. Denormalize keypoints (-1..1 -> 0..W).
        3. Draw lines and dots. If keypoint[3] (visibility) < threshold, skip it.
        """
        if canvas is None:
            canvas = np.zeros((self.resolution[0], self.resolution[1], 3), dtype=np.uint8)
        
        h, w = canvas.shape[:2]
        
        # Convert to numpy if needed
        if isinstance(keypoints, torch.Tensor):
            kp_np = keypoints.detach().cpu().numpy()
        else:
            kp_np = keypoints
            
        # Denormalize
        coords = self._denormalize(kp_np, (h, w))
        
        # Draw connections (lines)
        for start_idx, end_idx in self.connections:
            if start_idx >= len(coords) or end_idx >= len(coords):
                continue
                
            p1 = coords[start_idx]
            p2 = coords[end_idx]
            
            # Check visibility if channel exists
            v1 = kp_np[start_idx, 3] if kp_np.shape[1] > 3 else 1.0
            v2 = kp_np[end_idx, 3] if kp_np.shape[1] > 3 else 1.0
            
            if v1 > self.confidence_threshold and v2 > self.confidence_threshold:
                pt1 = (int(p1[0]), int(p1[1]))
                pt2 = (int(p2[0]), int(p2[1]))
                cv2.line(canvas, pt1, pt2, self.default_line_color, 2)
        
        # Draw joints (dots)
        for i, p in enumerate(coords):
            v = kp_np[i, 3] if kp_np.shape[1] > 3 else 1.0
            if v > self.confidence_threshold:
                pt = (int(p[0]), int(p[1]))
                cv2.circle(canvas, pt, 3, self.default_dot_color, -1)
                
        return canvas

    def draw_sequence(self, sequence: torch.Tensor) -> List[np.ndarray]:
        """
        Draw a sequence of poses. Sequence shape: (T, V, C)
        """
        frames = []
        for i in range(sequence.shape[0]):
            frames.append(self.draw_pose(sequence[i]))
        return frames

    def _denormalize(self, coords: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """
        Map normalized coordinates to pixel values based on canvas shape.
        Convention: -1 to 1 normalized space.
        -1 -> 0, 0 -> shape/2, 1 -> shape
        """
        h, w = shape
        # Rescale from [-1, 1] to [0, 1]
        rescaled = (coords[:, :2] + 1.0) / 2.0
        # Map to pixel space
        pixels = rescaled * np.array([w, h])
        return pixels
