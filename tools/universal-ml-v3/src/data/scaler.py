
import numpy as np
import json
from pathlib import Path
from typing import Dict, Any

class SkeletonScaler:
    def __init__(self, stats_path: Path = None):
        self.mean = None
        self.std = None
        if stats_path and stats_path.exists():
            self.load(stats_path)
            
    def load(self, path: Path):
        with open(path, "r") as f:
            stats = json.load(f)
        self.mean = np.array(stats["mean"], dtype=np.float32)
        self.std = np.array(stats["std"], dtype=np.float32)
        # Avoid div by zero
        self.std[self.std < 1e-6] = 1.0
        
    def transform(self, x: np.ndarray) -> np.ndarray:
        """
        x: (Time, Feats) or (Batch, Time, Feats)
        """
        if self.mean is None:
            return x
        return (x - self.mean) / self.std

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None:
            return x
        return (x * self.std) + self.mean
