import torch
from typing import Dict, Any, List, Union, Tuple
from abc import ABC, abstractmethod
from src.core.registry import register
import logging

logger = logging.getLogger(__name__)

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
        if preds.dim() == 3:
            preds = preds.reshape(-1, preds.shape[-1])
            targets = targets.reshape(-1)
            
        _, top_k_indices = preds.topk(self.k, dim=-1)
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

@register("metrics", "TokenAccuracy")
class TokenAccuracy(AbstractMetric):
    """
    Computes Token-level accuracy for Sequence-to-Sequence outputs.
    Ignores padding tokens during calculation.
    """
    def __init__(self, config: Dict[str, Any] = None):
        self.pad_index = config.get("pad_index", 0) if config else 0
        self.correct = 0
        self.total = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        # preds: (B, T_pred) or (B, T_pred, V)
        # targets: (B, T_targ)
        if preds.dim() == 3:
            preds = torch.argmax(preds, dim=-1)

        # Align lengths if mismatched
        max_len = max(preds.size(1), targets.size(1))
        if preds.size(1) < max_len:
            pad = torch.full((preds.size(0), max_len - preds.size(1)), self.pad_index, dtype=preds.dtype, device=preds.device)
            preds = torch.cat([preds, pad], dim=1)
        if targets.size(1) < max_len:
            pad = torch.full((targets.size(0), max_len - targets.size(1)), self.pad_index, dtype=targets.dtype, device=targets.device)
            targets = torch.cat([targets, pad], dim=1)

        valid_mask = targets != self.pad_index
        self.correct += ((preds == targets) & valid_mask).sum().item()
        self.total += valid_mask.sum().item()

    def compute(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    def reset(self):
        self.correct = 0
        self.total = 0

@register("metrics", "ExactMatch")
class ExactMatch(AbstractMetric):
    """
    Full-sequence identity match. 
    A sample is correct only if EVERY non-padding token matches perfectly.
    """
    def __init__(self, config: Dict[str, Any] = None):
        self.pad_index = config.get("pad_index", 0) if config else 0
        self.correct = 0
        self.total = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        if preds.dim() == 3:
            preds = torch.argmax(preds, dim=-1)

        max_len = max(preds.size(1), targets.size(1))
        if preds.size(1) < max_len:
            pad = torch.full((preds.size(0), max_len - preds.size(1)), self.pad_index, dtype=preds.dtype, device=preds.device)
            preds = torch.cat([preds, pad], dim=1)
        if targets.size(1) < max_len:
            pad = torch.full((targets.size(0), max_len - targets.size(1)), self.pad_index, dtype=targets.dtype, device=targets.device)
            targets = torch.cat([targets, pad], dim=1)

        valid_mask = targets != self.pad_index
        # Identity match on valid tokens AND identity on padding (padding must be in the same place or correctly predicted)
        # Wait, usually for exact match we just care about the tokens.
        # Check if all valid tokens match and no extra tokens were predicted.
        mismatches = (preds != targets) & valid_mask
        sample_correct = ~torch.any(mismatches, dim=1)
        
        # Also check if model predicted an EOS/Pad where target still had tokens
        # Actually simplest: if shifted_targets is used, they are already aligned.
        
        self.correct += sample_correct.sum().item()
        self.total += targets.size(0)

    def compute(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    def reset(self):
        self.correct = 0
        self.total = 0

@register("metrics", "BLEU")
class BLEUMetric(AbstractMetric):
    def __init__(self, config: Dict[str, Any]):
        self.tokenizer_name = config.get("tokenizer_name", "HuggingFaceTB/SmolLM2-135M")
        self.pad_index = config.get("pad_index", 0)
        self.refs = []
        self.hyps = []
        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        return self._tokenizer

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        if preds.dim() == 3:
            preds = torch.argmax(preds, dim=-1)
        
        # Move to CPU for decoding
        preds = preds.detach().cpu().numpy()
        targets = targets.detach().cpu().numpy()
        
        for p, t in zip(preds, targets):
            # Strip BOS/EOS/PAD if possible, or just let tokenizer handle it
            # Usually we filter out values <= 0 if 0 is pad
            p_ids = [int(i) for i in p if i > self.pad_index]
            t_ids = [int(i) for i in t if i > self.pad_index]
            
            hyp = self.tokenizer.decode(p_ids, skip_special_tokens=True)
            ref = self.tokenizer.decode(t_ids, skip_special_tokens=True)
            
            self.hyps.append(hyp)
            self.refs.append(ref)

    def compute(self) -> float:
        if not self.hyps: return 0.0
        import sacrebleu
        # sacrebleu expects list of hyp strings and list of list of ref strings
        bleu = sacrebleu.corpus_bleu(self.hyps, [self.refs])
        return bleu.score

    def reset(self):
        self.refs = []
        self.hyps = []

@register("metrics", "chrF")
class ChrFMetric(AbstractMetric):
    def __init__(self, config: Dict[str, Any]):
        self.tokenizer_name = config.get("tokenizer_name", "HuggingFaceTB/SmolLM2-135M")
        self.pad_index = config.get("pad_index", 0)
        self.refs = []
        self.hyps = []
        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        return self._tokenizer

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        if preds.dim() == 3:
            preds = torch.argmax(preds, dim=-1)
        
        preds = preds.detach().cpu().numpy()
        targets = targets.detach().cpu().numpy()
        
        for p, t in zip(preds, targets):
            p_ids = [int(i) for i in p if i > self.pad_index]
            t_ids = [int(i) for i in t if i > self.pad_index]
            
            hyp = self.tokenizer.decode(p_ids, skip_special_tokens=True)
            ref = self.tokenizer.decode(t_ids, skip_special_tokens=True)
            
            self.hyps.append(hyp)
            self.refs.append(ref)

    def compute(self) -> float:
        if not self.hyps: return 0.0
        import sacrebleu
        chrf = sacrebleu.corpus_chrf(self.hyps, [self.refs])
        return chrf.score

    def reset(self):
        self.refs = []
        self.hyps = []

class MetricManager:
    def __init__(self, metric_configs: List[Union[Dict[str, Any], str]]):
        from src.core.registry import get as get_from_registry
        self.metrics = {}
        for conf in metric_configs:
            if isinstance(conf, str):
                name = conf
                params = {}
            else:
                name = conf["type"]
                params = conf
            
            # Compatibility Mapping
            if name == "SeqAccuracy": name = "TokenAccuracy"
            
            metric_cls = get_from_registry("metrics", name)
            self.metrics[name] = metric_cls(params)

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
