from abc import ABC, abstractmethod
from typing import List, Any

class Metric(ABC):
    """
    Abstract base for metrics.
    """
    @abstractmethod
    def compute(self, references: List[Any], predictions: List[Any]) -> float:
        pass
