import torch
import torch.nn as nn
from typing import List, Dict, Any, Callable, Optional, Union

class TaskAdapter:
    """
    Acts as the interface between the generic Runner and the specific specific Model/Data.
    Handles:
    1. Extracting correct inputs from batch dict.
    2. Computing Loss (encapsulated).
    3. Decoding outputs.
    """
    def __init__(
        self, 
        input_keys: List[str] = None, 
        target_keys: List[str] = None,
        output_keys: List[str] = None,
        loss_fn: Optional[Callable] = None,
        decode_fn: Optional[Callable] = None
    ):
        self.input_keys = input_keys or []
        self.target_keys = target_keys or []
        self.output_keys = output_keys or []
        self.loss_fn = loss_fn
        self.decode_fn = decode_fn

    def prepare_inputs(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Extracts model inputs from batch."""
        if not self.input_keys:
            return batch # Pass through if not specified
            
        return {k: batch[k] for k in self.input_keys if k in batch}

    def compute_loss(self, model_output: Any, batch: Dict[str, Any], **kwargs) -> torch.Tensor:
        """
        Computes loss using the provided loss_fn and target keys.
        """
        if self.loss_fn is None:
            raise NotImplementedError("TaskAdapter has no loss_fn defined.")
            
        # Extract targets
        targets = [batch[k] for k in self.target_keys if k in batch]
        
        # Assume loss_fn signature: loss_fn(output, *targets)
        # If model_output is dict, pass it? Or specific key?
        # For simplicity v2: pass model_output directly.
        
        return self.loss_fn(model_output, *targets, **kwargs)

    def decode(self, model_output: Any) -> Any:
        if self.decode_fn is None:
            return model_output # Pass through
        return self.decode_fn(model_output)
