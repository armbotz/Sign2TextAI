from abc import ABC, abstractmethod
from typing import List, Any

class Metric(ABC):
    """
    Abstract base for metrics.
    """
    @abstractmethod
    def reset(self):
        pass

    @abstractmethod
    def update(self, references: List[Any], predictions: List[Any]):
        pass

    @abstractmethod
    def compute(self) -> float:
        pass
