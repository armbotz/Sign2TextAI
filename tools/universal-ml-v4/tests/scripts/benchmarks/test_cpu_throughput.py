import pytest
import torch
from scripts.benchmarks.cpu_throughput import measure_throughput


class MockLoaderBlock:
    """Minimal mock that mimics RuntimeLoaderBlock with a .loader attribute."""
    def __init__(self, n=20, batch_size=4):
        self.n = n
        self.batch_size = batch_size

    @property
    def loader(self):
        return self

    def __iter__(self):
        for _ in range(self.n):
            yield {
                "keypoints": torch.randn(self.batch_size, 30, 86, 7),
                "class_id": torch.zeros(self.batch_size, dtype=torch.long),
            }

    def __len__(self):
        return self.n


def test_benchmark_run():
    """Run measure_throughput on dummy data."""
    loader = MockLoaderBlock(n=20)
    stats = measure_throughput(loader, num_batches=10, warmup=2)

    assert "batches_per_sec" in stats
    assert stats["batches_per_sec"] >= 0
    assert stats["samples"] > 0
