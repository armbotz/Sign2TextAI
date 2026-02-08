import torch

class RandomTimeMask:
    """
    Randomly masks out a contiguous chunk of time frames.
    """
    def __init__(self, prob: float = 0.1, max_size: int = 10):
        self.prob = prob
        self.max_size = max_size

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (Time, ...)
        """
        if self.prob <= 0: return x
        
        # Only apply mask with probability p
        if torch.rand(1).item() > self.prob:
            return x
            
        T = x.shape[0]
        if T <= 1: return x
        
        # Random mask length
        mask_len = torch.randint(1, self.max_size + 1, (1,)).item()
        mask_len = min(mask_len, T)
        
        # Random start index
        start = torch.randint(0, T - mask_len + 1, (1,)).item()
        
        # Clone to avoid in-place modification of shared memory if mmap
        x = x.clone() 
        x[start:start+mask_len] = 0.0
        return x
