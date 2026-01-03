from abc import ABC, abstractmethod
from typing import Dict, Any
from torch.utils.tensorboard import SummaryWriter
import os

class Logger(ABC):
    def __init__(self, log_dir: str):
        self.log_dir = log_dir

    @abstractmethod
    def log_metrics(self, metrics: Dict[str, float], step: int):
        pass

class TensorboardLogger(Logger):
    def __init__(self, log_dir: str):
        super().__init__(log_dir)
        self.writer = SummaryWriter(log_dir=log_dir)

    def log_metrics(self, metrics: Dict[str, float], step: int):
        for k, v in metrics.items():
            self.writer.add_scalar(k, v, step)
    
    def close(self):
        self.writer.close()
