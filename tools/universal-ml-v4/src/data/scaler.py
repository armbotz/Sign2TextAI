import torch
from typing import Optional

class WelfordScaler:
    """
    Pure logic for Welford's algorithm. 
    Handles edge cases like zero variance or uninitialized state.
    """
    def __init__(self, dim: int):
        """
        Init stats. Set `is_fitted=False`.
        """
        self.dim = dim
        self.count = 0
        self.mean = torch.zeros(dim)
        self.m2 = torch.zeros(dim)
        self.is_fitted = False

    def partial_fit(self, x: torch.Tensor):
        """
        Update stats using vectorized Welford's algorithm.
        Expects x of shape (..., dim)
        """
        if x.dim() > 1:
            # Flatten all dimensions except the last one
            x = x.view(-1, self.dim)
        elif x.dim() == 1:
            if self.dim == 1:
                x = x.view(-1, 1)
            else:
                x = x.unsqueeze(0)
        
        batch_count = x.size(0)
        batch_mean = torch.mean(x, dim=0)
        batch_m2 = torch.sum((x - batch_mean)**2, dim=0)
        
        new_count = self.count + batch_count
        
        if self.count == 0:
            self.mean = batch_mean
            self.m2 = batch_m2
        else:
            delta = batch_mean - self.mean
            self.mean = (self.count * self.mean + batch_count * batch_mean) / new_count
            self.m2 = self.m2 + batch_m2 + (delta**2) * self.count * batch_count / new_count
            
        self.count = new_count
        self.is_fitted = True

    def transform(self, x: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
        """
        Normalize. If std < epsilon, use 1.0 to avoid div/0. 
        Raise error if not fitted.
        """
        self._check_fitted()
        
        # std = sqrt(m2 / count)
        std = torch.sqrt(self.m2 / self.count)
        
        # Handle zero variance
        safe_std = torch.where(std < epsilon, torch.ones_like(std), std)
        
        return (x - self.mean) / safe_std

    def _check_fitted(self):
        """
        Raise RuntimeError if not fitted.
        """
        if not self.is_fitted:
            raise RuntimeError("WelfordScaler must be fitted before calling transform.")

    def get_state(self) -> dict:
        return {
            "mean": self.mean,
            "m2": self.m2,
            "count": self.count,
            "is_fitted": self.is_fitted
        }

    def load_state(self, state: dict):
        self.mean = state["mean"]
        self.m2 = state["m2"]
        self.count = state["count"]
        self.is_fitted = state["is_fitted"]
