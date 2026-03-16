import pytest
import torch
from src.core.types import Sample, Batch, VideoMetadata, validate_sample

def test_instantiate_sample():
    """
    Create a Sample object with valid data.
    Expect: Success.
    """
    sample = Sample(
        keypoints=torch.randn(10, 86, 3),
        text="hello",
        metadata={"id": "test_1"}
    )
    assert sample.text == "hello"
    assert sample.keypoints.shape == (10, 86, 3)
    assert sample.metadata["id"] == "test_1"

def test_validate_sample_success():
    """
    Test validate_sample with valid dict and object.
    """
    sample_obj = Sample(keypoints=torch.randn(5, 5), text="test")
    assert validate_sample(sample_obj) is True
    
    sample_dict = {
        "keypoints": torch.randn(5, 5),
        "text": "test"
    }
    assert validate_sample(sample_dict) is True

def test_validate_schema_mismatch():
    """
    Pass a dict missing required keys to validate_sample.
    Expect: Return False.
    """
    invalid_dict = {"text": "missing keypoints"}
    assert validate_sample(invalid_dict) is False
    
    invalid_type = {"keypoints": [1, 2, 3], "text": "wrong type"}
    assert validate_sample(invalid_type) is False

def test_instantiate_video_metadata():
    meta = VideoMetadata(video_path="path/to/video.mp4", gloss="HELLO", split="train")
    assert meta.gloss == "HELLO"
    assert meta.split == "train"

def test_instantiate_batch():
    batch = Batch(
        keypoints=torch.randn(2, 10, 86, 3),
        tokens=torch.randint(0, 100, (2, 5)),
        metadata=[{"id": "s1"}, {"id": "s2"}]
    )
    assert batch.keypoints.shape == (2, 10, 86, 3)
    assert len(batch.metadata) == 2
