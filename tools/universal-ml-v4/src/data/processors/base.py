from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

class AbstractDataProcessor(ABC):
    """
    Base class for Offline Processors that convert Raw Data to Arrow format.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

    @abstractmethod
    def process(self, raw_path: str, output_path: str):
        """
        Abstract method. Convert raw data to Arrow.
        """
        pass
