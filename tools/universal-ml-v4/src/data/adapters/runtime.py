from typing import Dict, Any, List, Optional
import torch
import torch.nn as nn
from src.data.adapters.base import AbstractDataAdapter
from src.data.tokenizer import TokenizerWrapper
from src.data.scaler import WelfordScaler
from src.core.registry import register

@register("adapters", "RuntimeDataAdapter")
class RuntimeDataAdapter(AbstractDataAdapter):
    """
    The logic layer that maps Data rows to Tensors, 
    applies the Tokenizer, Scaler, and Augmentations.
    """
    def __init__(
        self, 
        tokenizer: Optional[TokenizerWrapper] = None, 
        scaler: Optional[WelfordScaler] = None, 
        augmentations: Optional[List[nn.Module]] = None, 
        text_augmentations: Optional[Any] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Inject dependencies and augmentation modules.
        """
        super().__init__(config)
        self.tokenizer = tokenizer
        self.scaler = scaler
        self.augmentations = nn.ModuleList(augmentations) if augmentations else nn.ModuleList()
        self.text_augmentations = text_augmentations

    def get_item(self, row: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        1. Extract text -> Tokenize (with optional Text Augmentation).
        2. Extract keypoints -> Scale.
        3. Apply Geometric/Signal Augmentations.
        4. Return dict.
        """
        # 1. Handle Text
        text = row.get("text", "")
        
        # Apply tokenizer
        if self.tokenizer:
            tokens = self.tokenizer.encode(text)
            # Apply text augmentation if present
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

        # Apply Scaling
        if self.scaler:
            kp = self.scaler.transform(kp)

        # 3. Apply Visual Augmentations (Geometric, Signal)
        for aug in self.augmentations:
            kp = aug(kp)

        # 4. Extract class_id for classification (from metadata)
        metadata = row.get("metadata", {})
        class_id = metadata.get("class_id", -1)

        return {
            "keypoints": kp,
            "tokens": tokens_tensor,
            "class_id": torch.tensor(class_id, dtype=torch.long),
            "text": text # Keep original text for debugging
        }
