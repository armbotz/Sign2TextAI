import torch
from typing import Dict, Any, List
from abc import ABC, abstractmethod
from src.core.registry import register

class AbstractMetric(ABC):
    @abstractmethod
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        pass
    @abstractmethod
    def compute(self) -> float:
        pass
    @abstractmethod
    def reset(self):
        pass

@register("metrics", "Accuracy")
class Accuracy(AbstractMetric):
    def __init__(self, config: Dict = None):
        self.correct = 0
        self.total = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        if preds.dim() > 1:
            indices = torch.argmax(preds, dim=-1)
        else:
            indices = preds
            
        self.correct += (indices == targets).sum().item()
        self.total += targets.numel()

    def compute(self) -> float:
        if self.total == 0:
            return 0.0
        return self.correct / self.total

    def reset(self):
        self.correct = 0
        self.total = 0

@register("metrics", "TopKAccuracy")
class TopKAccuracy(AbstractMetric):
    def __init__(self, config: Dict[str, Any]):
        self.k = config.get("k", 5)
        self.correct = 0
        self.total = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        # preds: (B, C) or (B, T, C)
        # targets: (B) or (B, T)
        if preds.dim() == 3:
            # Flatten B and T
            preds = preds.reshape(-1, preds.shape[-1])
            targets = targets.reshape(-1)
            
        _, top_k_indices = preds.topk(self.k, dim=-1)
        
        # Expand targets to match top_k_indices shape: (N, K)
        correct_mask = top_k_indices.eq(targets.unsqueeze(-1).expand_as(top_k_indices))
        
        self.correct += correct_mask.sum().item()
        self.total += targets.numel()

    def compute(self) -> float:
        if self.total == 0:
            return 0.0
        return self.correct / self.total

    def reset(self):
        self.correct = 0
        self.total = 0

class MetricManager:
    """
    Orchestrates multiple metrics.
    """
    def __init__(self, metric_configs: List[Dict[str, Any]]):
        from src.core.registry import get as get_from_registry
        self.metrics = {}
        for conf in metric_configs:
            name = conf["type"]
            metric_cls = get_from_registry("metrics", name)
            self.metrics[name] = metric_cls(conf)

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        for m in self.metrics.values():
            m.update(preds, targets)

    def compute(self) -> Dict[str, float]:
        results = {}
        for name, m in self.metrics.items():
            results[name] = m.compute()
        return results

    def reset(self):
        for m in self.metrics.values():
            m.reset()
