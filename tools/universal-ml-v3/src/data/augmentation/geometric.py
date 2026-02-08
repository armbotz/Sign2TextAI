import torch
import math

def get_rotation_matrix(angle_rad: float, axis: str = 'z') -> torch.Tensor:
    """Returns 3x3 rotation matrix."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    
    if axis == 'x':
        return torch.tensor([
            [1, 0, 0],
            [0, c, -s],
            [0, s, c]
        ])
    elif axis == 'y': # Vertical axis
        return torch.tensor([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ])
    else: # z - In-plane rotation
        return torch.tensor([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ])

class RandomRotate:
    def __init__(self, degrees: float = 10.0, axis: str = 'z'):
        self.degrees = degrees
        self.axis = axis

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (..., 3) (Time, Nodes, 3)
        Returns:
            Rotated tensor
        """
        if self.degrees <= 0:
            return x
            
        noise = (torch.rand(1).item() - 0.5) * 2 * self.degrees
        rad = noise * math.pi / 180.0
        
        rot_mat = get_rotation_matrix(rad, self.axis).to(x.device, x.dtype)
        
        # x is (..., 3). Matrix is (3, 3).
        # We want x @ mat.T
        return torch.matmul(x, rot_mat.t())

class RandomScale:
    def __init__(self, scale_factor: float = 0.1):
        self.scale_factor = scale_factor
        
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        scales x, y, z by random factor [1-s, 1+s]
        """
        if self.scale_factor <= 0: 
            return x
            
        noise = (torch.rand(1).item() - 0.5) * 2 * self.scale_factor
        scale = 1.0 + noise
        return x * scale
