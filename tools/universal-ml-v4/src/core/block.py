from typing import Any, Dict
from abc import ABC, abstractmethod

class Block(ABC):
    """
    The base class for all Data Pipeline Cells.
    """
    def __init__(self, config: Dict):
        self.config = config

    @abstractmethod
    def process(self, data: Any) -> Any:
        pass

    def get_state(self) -> Dict:
        return {}

    def load_state(self, state: Dict):
        pass
