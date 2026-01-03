import torch
from abc import ABC, abstractmethod
from typing import Dict, Any

class AbstractRunner(ABC):
    """
    Abstract base class for all execution runners.
    """
    def __init__(self, config: Dict[str, Any], output_dir: str):
        self.config = config
        self.output_dir = output_dir
        
    @abstractmethod
    def run(self):
        """
        Main execution method.
        """
        pass
