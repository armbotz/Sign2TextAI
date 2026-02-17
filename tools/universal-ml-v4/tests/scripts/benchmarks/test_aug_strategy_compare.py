import pytest
import torch.nn as nn
from scripts.benchmarks.aug_strategy_compare import measure_strategy

class IdentityAug(nn.Module):
    def forward(self, x):
        return x

def test_measure_strategy():
    aug = IdentityAug()
    fps = measure_strategy(aug, batch_size=2, device="cpu", duration=0.1)
    assert fps >= 0
