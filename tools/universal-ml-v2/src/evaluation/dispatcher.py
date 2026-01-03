from typing import List, Dict, Any
from src.evaluation.metrics import Metric, WER, Accuracy
from src.core.registry import Registry, register

# Register metrics
@register("wer")
class WERMetric(WER): pass

@register("accuracy")
class AccuracyMetric(Accuracy): pass

class MetricDispatcher:
    """
    Manages a list of metrics and aggregates results.
    """
    def __init__(self, metric_configs: List[Dict[str, Any]]):
        self.metrics: Dict[str, Metric] = {}
        for cfg in metric_configs:
            name = cfg["name"] # e.g. "wer"
            cls = Registry.get(name)
            self.metrics[name] = cls()

    def update(self, references: List[str], predictions: List[str]) -> Dict[str, float]:
        """
        Computes all metrics for the current batch/epoch.
        returns: {'wer': 0.5, 'acc': 0.4}
        """
        results = {}
        for name, metric in self.metrics.items():
            results[name] = metric.compute(references, predictions)
        return results
