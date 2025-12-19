import numpy as np
from typing import Dict, Any
from ..core.processor import BaseProcessor

class KinematicsProcessor(BaseProcessor):
    """
    Computes kinematic features (Velocity, Acceleration).
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.confidence_threshold = config.get('confidence_threshold', 0.3)
        self.compute_acceleration = config.get('compute_acceleration', True)

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Computes kinematics.
        Input: data['coords_2d'], data['confidence']
        Output: data['kinematics'] (T, N, 4)
        """
        if 'coords_2d' not in data or 'confidence' not in data:
            return data
            
        coords = data['coords_2d']
        confidence = data['confidence']
        
        # Velocity
        velocity = np.zeros_like(coords)
        velocity[1:] = coords[1:] - coords[:-1]
        
        # Acceleration
        if self.compute_acceleration:
            acceleration = np.zeros_like(velocity)
            acceleration[1:] = velocity[1:] - velocity[:-1]
        else:
            acceleration = np.zeros_like(velocity)
            
        # Masking
        conf_expanded = confidence[:, :, np.newaxis]
        mask = (conf_expanded >= self.confidence_threshold).astype(np.float32)
        
        velocity *= mask
        acceleration *= mask
        
        features = np.concatenate([velocity, acceleration], axis=2)
        
        data['kinematics'] = features.astype(np.float32)
        
        return data
