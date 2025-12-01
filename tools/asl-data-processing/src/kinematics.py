import numpy as np

class Kinematics:
    """
    Computes kinematic features (Velocity, Acceleration) from coordinate data.
    Applies masking based on confidence scores to prevent noise amplification.
    """
    def __init__(self, confidence_threshold: float = 0.3):
        self.confidence_threshold = confidence_threshold

    def compute(self, coords: np.ndarray, confidence: np.ndarray, fps: float = 10.0) -> np.ndarray:
        """
        Computes velocity and acceleration.
        
        Args:
            coords: (T, N, 2) array of x, y coordinates.
            confidence: (T, N) array of confidence/visibility scores.
            fps: Frames per second (used to scale derivatives, though often ignored in DL).
                 We will NOT scale by FPS to keep units in "per frame" for simplicity, 
                 or we can. Let's stick to per-frame differences (delta) as it's standard.
                 
        Returns:
            (T, N, 4) array containing [vx, vy, ax, ay].
        """
        T, N, D = coords.shape
        
        # 1. Velocity (First Derivative)
        # V_t = P_t - P_{t-1}
        # Pad with 0 at the beginning to keep shape T
        velocity = np.zeros_like(coords)
        velocity[1:] = coords[1:] - coords[:-1]
        
        # 2. Acceleration (Second Derivative)
        # A_t = V_t - V_{t-1}
        acceleration = np.zeros_like(velocity)
        acceleration[1:] = velocity[1:] - velocity[:-1]
        
        # 3. Masking
        # If confidence is low, we assume the point is unreliable/missing.
        # Derivatives of noisy/missing points create huge spikes.
        # We mask V and A where confidence < threshold.
        
        # Expand confidence to (T, N, 1) for broadcasting
        conf_expanded = confidence[:, :, np.newaxis]
        
        # Mask: 1 if reliable, 0 if unreliable
        mask = (conf_expanded >= self.confidence_threshold).astype(np.float32)
        
        # Apply mask
        # Note: If t-1 was unreliable, V_t might be garbage. 
        # A stricter mask would be (conf[t] & conf[t-1]).
        # For now, simple masking based on current frame reliability is a good start.
        velocity *= mask
        acceleration *= mask
        
        # Stack features: [vx, vy, ax, ay]
        # Shape: (T, N, 4)
        features = np.concatenate([velocity, acceleration], axis=2)
        
        return features
