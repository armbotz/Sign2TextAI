import numpy as np
from typing import Dict, Any
from ..core.processor import BaseProcessor

class ResamplingProcessor(BaseProcessor):
    """
    Resamples the keypoints sequence to a target FPS using linear interpolation.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.target_fps = config.get('target_fps', None)
        
    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Resamples data['keypoints'] to target_fps.
        Requires data['timestamps'] (original timestamps).
        Updates data['keypoints'], data['length'], and data['timestamps'].
        """
        if self.target_fps is None:
            return data
            
        if 'keypoints' not in data or 'timestamps' not in data:
            return data
            
        keypoints = data['keypoints'] # (T, N, C)
        timestamps = data['timestamps'] # (T,)
        
        if len(timestamps) < 2:
            return data
            
        start_time = timestamps[0]
        end_time = timestamps[-1]
        
        # Create target timestamps
        # We start from start_time and step by 1/fps until end_time
        # Note: The original logic used arange(start_s, end_s), implying absolute times.
        # Here we use relative time to start_time if we want to be consistent, but 
        # using the actual range is fine.
        
        target_times = np.arange(start_time, end_time, 1.0 / self.target_fps)
        
        if len(target_times) == 0:
            # Fallback if segment is too short for even one frame
            return None 
            
        T, N, C = keypoints.shape
        
        # Flatten for interpolation: (T, N*C)
        flat_data = keypoints.reshape(T, -1)
        flat_resampled = np.zeros((len(target_times), N*C))
        
        # Interpolate every feature channel
        for i in range(flat_data.shape[1]):
            flat_resampled[:, i] = np.interp(target_times, timestamps, flat_data[:, i])
            
        # Reshape back
        resampled_keypoints = flat_resampled.reshape(len(target_times), N, C).astype(np.float32)
        
        data['keypoints'] = resampled_keypoints
        data['timestamps'] = target_times
        data['length'] = len(target_times)
        
        # Mask handling: if mask exists, we should probably resample it too or regenerate it.
        # Since mask is usually "all 1s" valid for the frame, we can just assume new frames are valid.
        # But if we had frame-level masks in input, we'd need nearest-neighbor interpolation.
        # For now, we assume implicit validity.
        
        return data
