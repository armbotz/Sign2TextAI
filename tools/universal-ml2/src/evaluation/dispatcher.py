from typing import List, Dict
from .metrics import Metric

class MetricDispatcher:
    def __init__(self, metrics: List[Metric]):
        self.metrics = metrics

    def reset(self):
        for m in self.metrics:
            m.reset()

    def update(self, preds, targets):
        for m in self.metrics:
            m.update(preds, targets)

    def compute(self) -> Dict[str, float]:
        results = {}
        for m in self.metrics:
            results[m.name] = m.compute()
        return results
