from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseProcessor(ABC):
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @abstractmethod
    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process the data dictionary.
        Returns the modified dictionary or None if the sample should be dropped.
        """
        pass
