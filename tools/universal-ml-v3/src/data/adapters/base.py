from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple
import torch
from src.core.config import DataConfig

class AbstractDataAdapter(ABC):
    """
    Abstract base class for Data Adapters.
    Adapters are responsible for:
    1. Reading data from source (Arrow, disk, memory).
    2. Applying augmentations.
    3. Formatting as PyTorch Tensors.
    """
    def __init__(self, config: DataConfig, split: str = "train"):
        self.config = config
        self.split = split
    
    @abstractmethod
    def __len__(self) -> int:
        pass
    
    @abstractmethod
    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Returns a single sample.
        Contract:
            - 'features': torch.Tensor, shape (Time, Channels)
            - 'text': str, raw label
            - 'token_ids': torch.Tensor (Optional), tokenized label
            - 'index': int, global index
        """
        pass

    @property
    @abstractmethod
    def input_shape(self) -> Tuple[int, ...]:
        """
        Returns the shape of a single time-step (e.g., num_channels).
        Does not include Time dimension.
        """
        pass

    @property
    def target_vocab_size(self) -> int:
        """Returns size of vocabulary if applicable."""
        return 0
