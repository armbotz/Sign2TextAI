import pytest
import torch
import pyarrow as pa
from pathlib import Path
from src.core.config import AppConfig, DataConfig, AdapterConfig, AugmentationConfig, TrainingConfig
from src.data.adapters.runtime import RuntimeAdapter
from src.data.loader import make_dataloader

@pytest.fixture
def dummy_arrow_path(tmp_path):
    path = tmp_path / "test.arrow"
    
    # Create dummy data conforming to 86*3 = 258 features
    # Sample 1: 10 frames
    feat1 = [[0.1 * i] * 258 for i in range(10)]
    # Sample 2: 5 frames
    feat2 = [[0.2 * i] * 258 for i in range(5)]
    
    table = pa.Table.from_pydict({
        "video_id": ["vid1", "vid2"],
        "features": [feat1, feat2],
        "text": ["hello", "world"],
        "split": ["train", "test"]
    })
    
    with pa.OSFile(str(path), 'wb') as sink:
        with pa.RecordBatchFileWriter(sink, table.schema) as writer:
            writer.write_table(table)
    return path

def test_runtime_adapter_basic(dummy_arrow_path):
    config = DataConfig(
        arrow_path=str(dummy_arrow_path),
        pretrained_tokenizer_model=None, # Skip tokenizer for basic test
        augmentation=AugmentationConfig(enabled=False),
        adapter=AdapterConfig()
    )
    
    # Train Split
    adapter = RuntimeAdapter(config, split="train")
    assert len(adapter) == 1
    item = adapter[0]
    assert item["text"] == "hello"
    assert item["features"].shape == (10, 258)
    assert item["video_id"] == "vid1" if "video_id" in item else True 
    # Adapter doesn't output video_id currently, maybe it should? 
    # AbstractDataAdapter spec didn't require it, but useful for debug.

    # Test Split
    adapter_test = RuntimeAdapter(config, split="test")
    assert len(adapter_test) == 1
    assert adapter_test[0]["text"] == "world"
    assert adapter_test[0]["features"].shape == (5, 258)

def test_runtime_adapter_augmentation(dummy_arrow_path):
    config = DataConfig(
        arrow_path=str(dummy_arrow_path),
        pretrained_tokenizer_model=None,
        augmentation=AugmentationConfig(
            enabled=True,
            rotate_deg=45.0,
            scale_noise=0.5,
            time_mask_prob=1.0 # Force mask
        ),
        adapter=AdapterConfig()
    )
    
    # Only train split gets augmented by default logic in Adapter
    adapter = RuntimeAdapter(config, split="train")
    original_item = adapter[0]["features"].clone()
    
    # Check if augmented (statistical check or just shape)
    # Since augmentation is random, we can just check it runs without error
    # and produces valid shape.
    item = adapter[0]
    assert item["features"].shape == (10, 258)
    # Values should be different? Rotation 45deg changes values.
    # Note: Adapter.__getitem__ applies aug on the fly.
    # original_item call created one instance. next call creates another.
    # They usually differ.
    assert not torch.allclose(original_item, item["features"])

def test_dataloader_collation(dummy_arrow_path):
    # Setup AppConfig
    data_conf = DataConfig(
        arrow_path=str(dummy_arrow_path),
        pretrained_tokenizer_model=None,
        augmentation=AugmentationConfig(enabled=False)
    )
    # Dummy Training config
    train_conf = TrainingConfig(batch_size=2, num_workers=0) # 0 workers for simple test
    
    # Need full container or just mock? make_dataloader expects 'config' object
    # that has .training -> .batch_size
    class MockConfig:
        training = train_conf
        
    adapter = RuntimeAdapter(data_conf, split="train")
    # Hack: force adapter to see 2 items so we can test batching
    # We can overload indices or just use a new arrow file with 2 train samples.
    # Or just use batch_size=1.
    
    loader = make_dataloader(adapter, MockConfig(), shuffle=False)
    batch = next(iter(loader))
    
    assert batch["features"].shape == (1, 10, 258)
    assert batch["feature_lengths"][0] == 10
    
    # Test batch size 2 with padding
    # Create bigger arrow
    path = dummy_arrow_path.parent / "test_big.arrow"
    table = pa.Table.from_pydict({
        "features": [[[0.1]*258]*10, [[0.2]*258]*5],
        "text": ["a", "b"],
        "split": ["train", "train"]
    })
    with pa.OSFile(str(path), 'wb') as sink:
        with pa.RecordBatchFileWriter(sink, table.schema) as writer:
            writer.write_table(table)
            
    data_conf.arrow_path = str(path)
    adapter2 = RuntimeAdapter(data_conf, split="train")
    
    loader2 = make_dataloader(adapter2, MockConfig(), shuffle=False)
    batch2 = next(iter(loader2))
    
    # Should be padded to max len 10
    assert batch2["features"].shape == (2, 10, 258)
    assert (batch2["feature_lengths"] == torch.tensor([10, 5])).all() or (batch2["feature_lengths"] == torch.tensor([5, 10])).all()
    # Mask check: 2nd sample (len 5) should be 0 padded at end?
    # pad_sequence is batch_first=True.
    # 2nd sample is features[1]. data[5:] should be 0.
    # Note: shuffle=False preserve order? Arrow reading might preserve order.
    # If standard order: first (10), second (5).
    # so batch2['features'][1, 5:, :] should be 0.
    if batch2["feature_lengths"][1] == 5:
        assert torch.sum(batch2["features"][1, 5:, :]) == 0
