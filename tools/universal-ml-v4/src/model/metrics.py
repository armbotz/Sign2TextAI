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

@register("metrics", "WordErrorRate")
class WordErrorRate(AbstractMetric):
    """
    Computes Token Error Rate (Levenshtein Distance) across a batch.
    For CTC tasks, `preds` are the unaligned (T, B, C) logits that must be greedy-decoded first.
    """
    def __init__(self, config: Dict = None):
        self.total_errors = 0
        self.total_tokens = 0
        self.blank_index = config.get("blank_index", 18244) if config else 18244

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        # CTC Outputs natively arrive as (T, B, C) logs. Transpose to (B, T, C) for inference processing.
        if preds.dim() == 3 and preds.shape[0] != targets.shape[0]:
            preds = preds.transpose(0, 1)

        # 1. Greedy Decode the Max Probability indices
        if preds.dim() > 1:
            indices = torch.argmax(preds, dim=-1)
        else:
            indices = preds

        # Detach and move to CPU for fast structural loop comparison
        indices = indices.detach().cpu().numpy()
        targets = targets.detach().cpu().numpy()
        
        batch_size = targets.shape[0]
        
        for i in range(batch_size):
            # Parse network predictions (Drop repeated tokens & blanks natively via CTC rules)
            pred_seq = []
            prev_token = -1
            for p in indices[i]:
                if p != self.blank_index and p != prev_token:
                    pred_seq.append(p)
                prev_token = p
                
            # Filter padding tokens (padded with blank_index, not 0, to avoid masking real token 0)
            targ_seq = [t for t in targets[i] if t != self.blank_index]

            self.total_errors += self._levenshtein_distance(pred_seq, targ_seq)
            self.total_tokens += len(targ_seq)

    def compute(self) -> float:
        if self.total_tokens == 0:
            return 0.0
        return self.total_errors / self.total_tokens
        
    def reset(self):
        self.total_errors = 0
        self.total_tokens = 0

    def _levenshtein_distance(self, ref: List[int], hyp: List[int]) -> int:
        if len(ref) == 0:
            return len(hyp)
        if len(hyp) == 0:
            return len(ref)
            
        d = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
        
        for i in range(len(ref) + 1):
            d[i][0] = i
        for j in range(len(hyp) + 1):
            d[0][j] = j
            
        for i in range(1, len(ref) + 1):
            for j in range(1, len(hyp) + 1):
                cost = 0 if ref[i - 1] == hyp[j - 1] else 1
                d[i][j] = min(
                    d[i - 1][j] + 1,      # deletion
                    d[i][j - 1] + 1,      # insertion
                    d[i - 1][j - 1] + cost # substitution
                )
        return d[len(ref)][len(hyp)]

@register("metrics", "SeqAccuracy")
class SeqAccuracy(AbstractMetric):
    """
    Computes Token-level accuracy for Sequence-to-Sequence outputs.
    Compares two 2D tensors of shape (Batch, Token_Len) handling varying lengths and padding.
    """
    def __init__(self, config: Dict[str, Any]):
        self.pad_index = config.get("pad_index", 0)
        self.correct = 0
        self.total = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        # preds: (B, T_pred)
        # targets: (B, T_targ)
        
        # Determine the maximum sequence length dynamically
        max_len = max(preds.size(1), targets.size(1))
        
        # Pad shorter sequences to match the max length to allow element-wise comparison
        if preds.size(1) < max_len:
            pad_tensor = torch.full((preds.size(0), max_len - preds.size(1)), self.pad_index, dtype=preds.dtype, device=preds.device)
            preds = torch.cat([preds, pad_tensor], dim=1)
            
        if targets.size(1) < max_len:
            pad_tensor = torch.full((targets.size(0), max_len - targets.size(1)), self.pad_index, dtype=targets.dtype, device=targets.device)
            targets = torch.cat([targets, pad_tensor], dim=1)
            
        # Create a boolean mask to ignore padding in the targets
        valid_mask = targets != self.pad_index
        
        # Count matches where targets are valid
        correct_matches = ((preds == targets) & valid_mask).sum().item()
        total_valid = valid_mask.sum().item()
        
        self.correct += correct_matches
        self.total += total_valid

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
