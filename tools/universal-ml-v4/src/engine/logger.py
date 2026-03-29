import logging
import os
import json
from typing import Dict, Any, List, Optional

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    TENSORBOARD_AVAILABLE = False

class AbstractBackend:
    def log_metrics(self, metrics: Dict[str, float], step: int):
        pass
    def log_hyperparams(self, params: Dict[str, Any]):
        pass

class ConsoleBackend(AbstractBackend):
    def __init__(self):
        self.logger = logging.getLogger("ConsoleLogger")

    def log_metrics(self, metrics: Dict[str, float], step: int):
        formatted = []
        for k, v in metrics.items():
            if k == "lr":
                formatted.append(f"{k}: {v:.2e}")
            else:
                formatted.append(f"{k}: {v:.4f}")
        msg = f"Step {step}: " + " | ".join(formatted)
        self.logger.info(msg)

class TensorBoardBackend(AbstractBackend):
    def __init__(self, log_dir: str):
        if not TENSORBOARD_AVAILABLE:
            raise ImportError("tensorboard is not installed.")
        self.writer = SummaryWriter(log_dir)

    def log_metrics(self, metrics: Dict[str, float], step: int):
        for k, v in metrics.items():
            self.writer.add_scalar(k, v, step)

    def log_hyperparams(self, params: Dict[str, Any]):
        self.writer.add_text("hyperparams", str(params))

class UnifiedLogger:
    """
    Aggregates multiple logging backends.
    """
    def __init__(self, log_dir: str, config: Dict[str, Any]):
        self.backends = []
        self.backends.append(ConsoleBackend())
        
        if config.get("use_tensorboard", True) and TENSORBOARD_AVAILABLE:
            tb_log_dir = os.path.join(log_dir, "logs")
            self.backends.append(TensorBoardBackend(tb_log_dir))
        elif config.get("use_tensorboard", True) and not TENSORBOARD_AVAILABLE:
            logging.warning("TensorBoard is enabled in config but 'tensorboard' package is missing.")

    def log_metrics(self, metrics: Dict[str, float], step: int):
        for b in self.backends:
            try:
                b.log_metrics(metrics, step)
            except Exception as e:
                print(f"Logger Error: {e}")

    def log_hyperparams(self, params: Dict[str, Any]):
        for b in self.backends:
            try:
                b.log_hyperparams(params)
            except Exception as e:
                print(f"Logger Error: {e}")
