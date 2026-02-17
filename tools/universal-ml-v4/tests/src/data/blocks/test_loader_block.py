import pytest
import torch
from src.data.blocks.loader import RuntimeLoaderBlock
from src.data.blocks.sources import Block
from src.data.adapters.base import AbstractDataAdapter

class MockSource(Block):
    def __init__(self, n=10):
        super().__init__({})
        self.n = n
    def __len__(self):
        return self.n
    def process(self, indices=None):
        target = indices if indices is not None else range(self.n)
        for i in target:
            yield {"keypoints": torch.ones(5, 10, 3) * i, "text": str(i)}

class MockAdapter(AbstractDataAdapter):
    def get_item(self, row):
        return {
            "keypoints": row["keypoints"],
            "tokens": torch.tensor([int(row["text"])]),
            "text": row["text"]
        }

def test_integration_batching():
    """
    Source yields 10 items. Batch size 4.
    Expect: Yield 3 batches (4, 4, 2).
    """
    source = MockSource(10)
    adapter = MockAdapter()
    config = {"batch_size": 4, "shuffle": False}
    
    loader_block = RuntimeLoaderBlock(source, adapter, config)
    
    batches = list(loader_block.process())
    assert len(batches) == 3
    assert batches[0]["keypoints"].shape[0] == 4
    assert batches[1]["keypoints"].shape[0] == 4
    assert batches[2]["keypoints"].shape[0] == 2
    
    # Check padding/values
    # Batch 0 should have texts "0", "1", "2", "3"
    assert batches[0]["text"] == ["0", "1", "2", "3"]

def test_stitching_integration():
    source = MockSource(10)
    adapter = MockAdapter()
    # Force stitching for everyone (prob=1.0)
    config = {"batch_size": 2, "stitch_prob": 1.0, "shuffle": False}
    
    loader_block = RuntimeLoaderBlock(source, adapter, config)
    batches = list(loader_block.process())
    
    # 10 items stitched into 5 virtual items. 
    # Batch size 2 -> 3 batches (2, 2, 1)
    assert len(batches) == 3
    # First item should be "0 + 1"
    assert batches[0]["text"][0] == "0 + 1"
    # Keypoints should be concatenated (5 + 5 = 10 frames)
    assert batches[0]["keypoints"].shape[1] == 10 
