import torch
import torch.nn as nn
from typing import Dict, Any, Union, List, Tuple
from src.core.registry import register, get as get_from_registry

class CompositeLoss(nn.Module):
    """
    Sum(weight_i * loss_i(preds, targets)).
    """
    def __init__(self, losses: List[Tuple[nn.Module, float]]):
        super().__init__()
        self.losses = nn.ModuleList([l for l, w in losses])
        self.weights = [w for l, w in losses]

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        total_loss = 0
        for (loss_fn, weight) in zip(self.losses, self.weights):
            total_loss += weight * loss_fn(preds, targets)
        return total_loss

class LossFactory:
    """
    Manages loss functions. Supports creating single losses or 'Composite Losses'.
    """
    @staticmethod
    def create(config: Union[str, Dict[str, Any], List[Dict[str, Any]]]) -> nn.Module:
        # 1. Single Loss by Name
        if isinstance(config, str):
            return LossFactory._get_loss(config)
            
        # 2. List of weighted losses (Composite)
        if isinstance(config, list):
            losses = []
            for item in config:
                loss_name = item["type"]
                weight = item.get("weight", 1.0)
                losses.append((LossFactory._get_loss(loss_name, item), weight))
            return CompositeLoss(losses)
            
        # 3. Single Dict
        if isinstance(config, dict):
            return LossFactory._get_loss(config["type"], config)

    @staticmethod
    def _get_loss(name: str, params: Dict = None) -> nn.Module:
        # Standard PyTorch losses
        if name == "CrossEntropy":
            return nn.CrossEntropyLoss()
        if name == "CTCLoss":
            # PyTorch default expects unreduced targets. Zero_infinity prevents NaN explosions.
            blank_idx = params.get("blank_index", -1) if params else -1
            return nn.CTCLoss(blank=blank_idx, zero_infinity=True)
        if name == "MSE":
            return nn.MSELoss()
        if name == "LabelSmoothing":
            return nn.CrossEntropyLoss(label_smoothing=params.get("smoothing", 0.1))
            
        # Custom registered losses
        try:
            loss_cls = get_from_registry("losses", name)
            return loss_cls(params or {})
        except Exception as e:
            raise ValueError(f"Unknown loss type: {name}. Error: {e}")
