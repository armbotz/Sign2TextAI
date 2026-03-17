from typing import Dict, Any, Optional
from abc import ABC, abstractmethod
import torch

class AbstractDataAdapter(ABC):
    """
    Base class for Runtime Adapters. 
    Defines how a raw Data Row (e.g., from Arrow) is converted to a Tensor Dict.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

    @abstractmethod
    def get_item(self, row: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Transform raw row data to tensors.
        """
        pass
