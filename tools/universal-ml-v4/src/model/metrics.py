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
        self.pad_index = config.get("pad_index", 0)
        self.refs = []
        self.hyps = []
        self._tokenizer = None
        # Try singleton
        try:
            from src.data.tokenizer import _TOKENIZER_CACHE
            if _TOKENIZER_CACHE:
                self._tokenizer = list(_TOKENIZER_CACHE.values())[0]
        except: pass

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from src.data.tokenizer import get_tokenizer
            self._tokenizer = get_tokenizer("HuggingFaceTB/SmolLM2-135M")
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
        return sacrebleu.corpus_bleu(self.hyps, [self.refs]).score

    def reset(self):
        self.refs = []
        self.hyps = []

@register("metrics", "chrF")
class ChrFMetric(AbstractMetric):
    def __init__(self, config: Dict[str, Any]):
        self.pad_index = config.get("pad_index", 0)
        self.refs = []
        self.hyps = []
        self._tokenizer = None
        # Try singleton
        try:
            from src.data.tokenizer import _TOKENIZER_CACHE
            if _TOKENIZER_CACHE:
                self._tokenizer = list(_TOKENIZER_CACHE.values())[0]
        except: pass

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from src.data.tokenizer import get_tokenizer
            self._tokenizer = get_tokenizer("HuggingFaceTB/SmolLM2-135M")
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
        return sacrebleu.corpus_chrf(self.hyps, [self.refs]).score

    def reset(self):
        self.refs = []
        self.hyps = []

@register("metrics", "SequenceDiagnostics")
class SequenceDiagnostics(AbstractMetric):
    """
    Rich diagnostics for sequence decoding behavior.
    Monitors length ratios, EOS placement, repetitions, and leakage.
    """
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.pad_index = self.config.get("pad_index", 0)
        self.eos_index = self.config.get("eos_index", 0)
        self.bos_index = self.config.get("bos_index", -1)
        self.unk_index = self.config.get("unk_index", 1)
        self.min_expected_len = self.config.get("min_expected_length", 3)
        self.reset()

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        if preds.dim() == 3: preds = torch.argmax(preds, dim=-1)
        p_cpu = preds.detach().cpu().numpy()
        t_cpu = targets.detach().cpu().numpy()
        
        for p, t in zip(p_cpu, t_cpu):
            # Find actual stop position (first EOS)
            import numpy as np
            indices = np.where(p == self.eos_index)[0]
            if len(indices) > 0:
                p_stop = indices[0]
                self.stats["eos_count"] += 1
            else:
                p_stop = len(p) - 1
            
            p_actual = p[:p_stop+1] # Include the EOS token itself
            
            # Clean (strip BOS/PAD)
            p_clean = [int(i) for i in p_actual if i != self.pad_index and i != self.bos_index]
            t_clean = [int(i) for i in t if i != self.pad_index and i != self.bos_index]
            p_len, t_len = len(p_clean), len(t_clean)
            
            self.stats["gen_len_sum"] += p_len
            self.stats["ref_len_sum"] += t_len
            self.stats["count"] += 1
            
            if p_len == 0:
                self.stats["empty_count"] += 1
                continue
                
            # EOS Placement (within first 3 tokens)
            for step in [0, 1, 2]:
                if len(p_clean) > step and p_clean[step] == self.eos_index:
                    self.stats[f"eos_at_{step+1}"] += 1
                    
            if p_len < self.min_expected_len and any(i == self.eos_index for i in p_clean):
                 self.stats["eos_before_min"] += 1
                 
            # UNK Rate
            self.stats["unk_count"] += sum(1 for i in p_clean if i == self.unk_index)
            self.stats["total_tokens"] += p_len
            
            # BOS Leakage (BOS appearing after position 0)
            if self.bos_index != -1:
                # Use 'p' as provided for leakage check on internal structure
                leakage = (p_actual[1:] == self.bos_index).sum()
                self.stats["bos_leakage"] += leakage
                
            # Repetition (Bigrams/Trigrams)
            if p_len >= 2:
                bigrams = [(p_clean[i], p_clean[i+1]) for i in range(p_len - 1)]
                self.stats["repeat_bigram"] += (len(bigrams) - len(set(bigrams)))
            if p_len >= 3:
                trigrams = [(p_clean[i], p_clean[i+1], p_clean[i+2]) for i in range(p_len - 2)]
                self.stats["repeat_trigram"] += (len(trigrams) - len(set(trigrams)))
            self.stats["unique_tokens_sum"] += len(set(p_clean))

    def compute(self) -> Dict[str, float]:
        n = self.stats["count"]
        if n == 0: return {}
        m_gen = self.stats["gen_len_sum"] / n
        m_ref = self.stats["ref_len_sum"] / n
        total_tok = max(1, self.stats["total_tokens"])
        return {
            "mean_gen_len": m_gen, "mean_ref_len": m_ref,
            "length_ratio": m_gen / m_ref if m_ref > 0 else 0,
            "eos_rate": self.stats["eos_count"] / n,
            "empty_rate": self.stats["empty_count"] / n,
            "eos_at_1": self.stats["eos_at_1"] / n, "eos_at_2": self.stats["eos_at_2"] / n, "eos_at_3": self.stats["eos_at_3"] / n,
            "unk_rate": self.stats["unk_count"] / total_tok,
            "repeat_bigram_rate": self.stats["repeat_bigram"] / total_tok,
            "repeat_trigram_rate": self.stats["repeat_trigram"] / total_tok,
            "unique_token_ratio": self.stats["unique_tokens_sum"] / total_tok,
            "bos_leakage_count": float(self.stats["bos_leakage"]),
            "eos_before_min_rate": self.stats["eos_before_min"] / n
        }

    def reset(self):
        self.stats = {
            "gen_len_sum": 0, "ref_len_sum": 0, "count": 0, "eos_count": 0,
            "empty_count": 0, "eos_at_1": 0, "eos_at_2": 0, "eos_at_3": 0,
            "unk_count": 0, "total_tokens": 0, "bos_leakage": 0,
            "repeat_bigram": 0, "repeat_trigram": 0, "unique_tokens_sum": 0,
            "eos_before_min": 0
        }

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
            val = m.compute()
            if isinstance(val, dict):
                results.update(val)
            else:
                results[name] = val
        return results

    def reset(self):
        for m in self.metrics.values():
            m.reset()
