import pytest
import torch
from scripts.benchmarks.cpu_throughput import measure
from src.data.blocks.loader import RuntimeLoaderBlock

class MockLoader:
    def __init__(self, n=10):
        self.n = n
    def process(self):
        for i in range(self.n):
            yield {"keypoints": torch.ones(2, 5, 3)} # batch size 2

def test_benchmark_run():
    """
    Run on dummy data.
    """
    loader = MockLoader(20)
    # duration 0.1 to run quickly
    stats = measure(loader, duration=0.1)
    
    assert "batches_per_sec" in stats
    assert stats["batches_per_sec"] >= 0
