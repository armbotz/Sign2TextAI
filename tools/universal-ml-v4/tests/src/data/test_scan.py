import pytest
import os
import tempfile
import torch
import json
from src.data.scan import DatasetScanJob
from src.data.blocks.sources import Block

class MockSource(Block):
    def __init__(self, n=10):
        super().__init__({})
        self.n = n
    def __len__(self):
        return self.n
    def process(self, indices=None):
        for i in range(self.n):
            # Each item is a 5x3 tensor of ones * i
            yield {"keypoints": torch.ones(5, 3) * i, "text": f"text_{i}"}

def test_full_scan():
    """
    Run on a dummy source with 10 items.
    Expect: stats.json and tokenizer files are created.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        source = MockSource(10)
        config = {
            "output_dir": tmpdir,
            "feature_dim": 3,
            "tokenizer_name": "hf-internal-testing/tiny-random-gpt2"
        }
        
        job = DatasetScanJob(source, config)
        stats = job.run()
        
        # 1. Check stats.json
        stats_path = os.path.join(tmpdir, "stats.json")
        assert os.path.exists(stats_path)
        
        with open(stats_path, "r") as f:
            data = json.load(f)
        
        assert data["count"] == 10 * 5 # 10 items, 5 frames each
        assert len(data["mean"]) == 3
        # Mean of 0..9 is 4.5
        assert pytest.approx(data["mean"][0]) == 4.5
        
        # 2. Check tokenizer files
        tokenizer_dir = os.path.join(tmpdir, "tokenizer")
        assert os.path.isdir(tokenizer_dir)
        assert len(os.listdir(tokenizer_dir)) > 0
