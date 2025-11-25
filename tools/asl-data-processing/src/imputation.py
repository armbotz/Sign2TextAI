import numpy as np
import pandas as pd
from typing import List, Dict, Any

class Imputer:
    """
    Handles missing data in landmark sequences.
    Strategy: Linear Interpolation.
    """
    def __init__(self):
        pass

    def process(self, keypoints: List[float], num_frames: int, num_features: int = 1629) -> List[float]:
        """
        Imputes missing frames in the flattened keypoints list.
        
        Args:
            keypoints: Flattened list of all keypoints for all frames.
            num_frames: Number of frames.
            num_features: Features per frame (default 1629).
            
        Returns:
            List[float]: Imputed flattened keypoints.
        """
        # Convert to numpy array (Frames, Features)
        data = np.array(keypoints).reshape(num_frames, num_features)
        
        # Identify empty frames (all zeros)
        # Note: In our data, missing hands are 0.0, but missing POSE means everything is likely 0.0 or NaN.
        # We need to be careful. If a frame is completely missing, we interpolate.
        # However, '0.0' is a valid coordinate? Unlikely for all points to be exactly 0.0.
        
        # Convert 0.0 to NaN for interpolation where appropriate?
        # Actually, let's look at the specific case: Missing Pose.
        # If the entire frame is 0.0, it's missing.
        
        # Check for frames where all values are 0 (or close to 0)
        frame_sums = np.abs(data).sum(axis=1)
        missing_mask = frame_sums == 0
        
        if not np.any(missing_mask):
            return keypoints # No missing frames
            
        # Convert missing frames to NaN so pandas can interpolate
        data[missing_mask] = np.nan
        
        # Create DataFrame for easy interpolation
        df = pd.DataFrame(data)
        
        # Linear Interpolation
        # limit_direction='both' allows filling edges if possible, but 'linear' usually needs bounds.
        # We can use bfill/ffill for edges.
        df = df.interpolate(method='linear', axis=0, limit_direction='both')
        df = df.bfill().ffill()
        
        # Fill remaining NaNs with 0.0 (if video is empty or unrecoverable)
        df = df.fillna(0.0)
        
        return df.values.flatten().tolist()
