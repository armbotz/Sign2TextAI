from abc import ABC, abstractmethod
from torch.utils.data import DataLoader
from typing import Any, Optional

class BaseDataProvider(ABC):
    """
    Abstract base class for all data providers.
    Responsible for loading data, preprocessing, and creating DataLoaders.
    """
    
    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def get_train_loader(self) -> DataLoader:
        """Returns the training DataLoader."""
        pass

    @abstractmethod
    def get_val_loader(self) -> DataLoader:
        """Returns the validation DataLoader."""
        pass
        
    @abstractmethod
    def get_test_loader(self) -> Optional[DataLoader]:
        """Returns the test DataLoader (optional)."""
        pass

    def get_preprocessor(self) -> Any:
        """
        Returns the preprocessor object (e.g., Tokenizer, Scaler).
        This should be serializable.
        """
        return None
