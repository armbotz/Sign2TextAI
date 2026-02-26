from typing import Dict, Any, List, Optional, Callable
import torch
import torch.nn as nn
from src.data.adapters.base import AbstractDataAdapter
from src.data.tokenizer import TokenizerWrapper
from src.core.registry import register

@register("adapters", "RuntimeDataAdapter")
class RuntimeDataAdapter(AbstractDataAdapter):
    """
    The logic layer that maps Data rows to Tensors, 
    applies the Normalizer, and Augmentations.
    
    task_mode controls tokenization:
      - "classification": skip tokenizer (uses class_id from metadata)
      - "seq2seq": run tokenizer on text (for sentence-level translation)
    """
    def __init__(
        self, 
        tokenizer: Optional[TokenizerWrapper] = None, 
        normalizer: Optional[Callable] = None, 
        augmentations: Optional[List[nn.Module]] = None, 
        text_augmentations: Optional[Any] = None,
        config: Optional[Dict[str, Any]] = None,
        task_mode: str = None,
    ):
        """
        Inject dependencies and augmentation modules.
        normalizer: callable (e.g. PoseNormalizer) that takes (T,V,C) and returns (T,V,C).
        task_mode: "classification" or "seq2seq". If None, auto-detects.
        """
        super().__init__(config)
        self.tokenizer = tokenizer
        self.normalizer = normalizer
        self.augmentations = nn.ModuleList(augmentations) if augmentations else nn.ModuleList()
        self.text_augmentations = text_augmentations
        self.task_mode = task_mode or "classification"

    def get_item(self, row: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        1. Extract text -> Tokenize (only in seq2seq mode).
        2. Extract keypoints -> Scale.
        3. Apply Geometric/Signal Augmentations.
        4. Return dict.
        """
        # 1. Handle Text
        text = row.get("text", "")
        
        # Only tokenize in seq2seq mode
        if self.task_mode == "seq2seq" and self.tokenizer:
            tokens = self.tokenizer.encode(text)
            if self.text_augmentations:
                tokens = self.text_augmentations.forward(tokens)
            tokens_tensor = torch.tensor(tokens, dtype=torch.long)
        else:
            tokens_tensor = torch.tensor([], dtype=torch.long)

        # 2. Handle Keypoints
        kp = row.get("keypoints")
        if not isinstance(kp, torch.Tensor):
            kp = torch.tensor(kp, dtype=torch.float32)
        else:
            kp = kp.to(torch.float32)

        # Apply Normalization (centering + per-sample standardization)
        # Normalizer runs on CPU — cheap, deterministic, uses .clone() internally
        if self.normalizer:
            kp = self.normalizer(kp)

        # NOTE: Augmentations are applied on GPU in DeepLearningRunner._run_batch()
        # for batched (B,T,V,C) processing. They are NOT applied here anymore.

        # 4. Extract class_id for classification (from metadata)
        metadata = row.get("metadata", {})
        class_id = metadata.get("class_id", -1)

        return {
            "keypoints": kp,
            "tokens": tokens_tensor,
            "class_id": torch.tensor(class_id, dtype=torch.long),
            "text": text # Keep original text for debugging
        }
