from typing import Dict, Any
import torch
from src.core.block import Block
from src.core.registry import register
from src.data.scaler import WelfordScaler

@register("blocks", "WelfordScalerBlock")
class WelfordScalerBlock(Block):
    """
    Implements Welford's Online Algorithm to compute Mean and Std Dev 
    of streaming tensors, and normalizes them.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.dim = config.get("feature_dim")
        if self.dim is None:
            raise ValueError("WelfordScalerBlock requires 'feature_dim' in config.")
        self.scaler = WelfordScaler(self.dim)
        self.mode = config.get("mode", "train") # 'train' (update+norm) or 'eval' (norm only)

    def process(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        1. Update running stats (if in train mode)
        2. Normalize input using current stats.
        """
        if self.mode == "train":
            # We must be careful: if we normalize with the stats WE JUST UPDATED,
            # that's different from normalizing with stats FROM PREVIOUS items.
            # Usually, online normalization uses the updated stats.
            self.scaler.partial_fit(tensor)
        
        return self.scaler.transform(tensor)

    def get_state(self) -> Dict[str, Any]:
        """
        Return {'mean': tensor, 'std': tensor, 'count': int}.
        """
        state = self.scaler.get_state()
        count = state["count"]
        m2 = state["m2"]
        
        if count > 0:
            std = torch.sqrt(m2 / count)
        else:
            std = torch.ones_like(state["mean"])
            
        return {
            "mean": state["mean"],
            "std": std,
            "count": count,
            "m2": m2
        }

    def load_state(self, state: Dict[str, Any]):
        """
        Load pre-computed stats (e.g., for inference).
        """
        if "m2" in state:
            m2 = state["m2"]
        elif "std" in state:
            m2 = (state["std"] ** 2) * state["count"]
        else:
            raise KeyError("State must contain 'm2' or 'std'")

        self.scaler.load_state({
            "mean": state["mean"],
            "m2": m2,
            "count": state["count"],
            "is_fitted": True
        })
