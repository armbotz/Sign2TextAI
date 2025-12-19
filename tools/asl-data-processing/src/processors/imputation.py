import numpy as np
import pandas as pd
from typing import Dict, Any
from ..core.processor import BaseProcessor

class ImputationProcessor(BaseProcessor):
    """
    Handles missing data in landmark sequences.
    Strategy: Linear Interpolation.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.method = config.get('method', 'linear')

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Imputes missing frames in the keypoints array.
        Expected data['keypoints']: (T, N, C) numpy array.
        """
        if 'keypoints' not in data:
            return data

        keypoints = data['keypoints']
        T, N, C = keypoints.shape
        
        # Flatten for processing: (T, N*C)
        flat_data = keypoints.reshape(T, -1)
        
        # Check for NaNs
        nan_mask = np.isnan(flat_data).any(axis=1)
        
        # Check for Zeros (legacy support)
        zero_mask = np.abs(flat_data).sum(axis=1) == 0
        
        missing_mask = nan_mask | zero_mask
        
        if not np.any(missing_mask):
            return data
            
        # Convert zeros to NaN so pandas can interpolate
        flat_data[zero_mask] = np.nan
        
        # Create DataFrame for easy interpolation
        df = pd.DataFrame(flat_data)
        
        # Linear Interpolation
        df = df.interpolate(method=self.method, axis=0, limit_direction='both')
        df = df.bfill().ffill()
        
        # Fill remaining NaNs with 0.0
        df = df.fillna(0.0)
        
        # Reshape back
        data['keypoints'] = df.values.reshape(T, N, C).astype(np.float32)
        
        return data
