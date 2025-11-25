from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple
import torch

class BaseModelAdapter(ABC):
    """
    Abstract base class for Model Adapters.
    Wraps the underlying model (PyTorch, XGBoost, etc.) and exposes a unified interface
    for training and inference.
    """
    
    def __init__(self, config: dict, device: str = "cpu"):
        self.config = config
        self.device = device

    @abstractmethod
    def train_step(self, batch: Any) -> Dict[str, float]:
        """
        Performs a single training step.
        Args:
            batch: A batch of data from the DataLoader.
        Returns:
            A dictionary of metrics (must include 'loss').
        """
        pass

    @abstractmethod
    def val_step(self, batch: Any) -> Dict[str, float]:
        """
        Performs a single validation step.
        Args:
            batch: A batch of data from the DataLoader.
        Returns:
            A dictionary of metrics.
        """
        pass

    @abstractmethod
    def save(self, path: str):
        """Saves the model state to the specified path."""
        pass

    @abstractmethod
    def load(self, path: str):
        """Loads the model state from the specified path."""
        pass
        
    def to(self, device: str):
        """Moves the model to the specified device."""
        self.device = device
