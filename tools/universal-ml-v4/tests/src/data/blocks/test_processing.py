import pytest
import pandas as pd
import os
import tempfile
import torch
import numpy as np
from src.data.blocks.processing import ASLMetadataBlock, MediaPipePoseBlock

def test_parse_csv():
    """
    Load a dummy CSV with 2 rows.
    Expect: Yield 2 dictionaries with correct fields.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test.csv")
        df = pd.DataFrame({
            "video_path": ["v1.mp4", "v2.mp4"],
            "gloss": ["HELLO", "WORLD"],
            "split": ["train", "val"],
            "signer_id": [1, 2]
        })
        df.to_csv(csv_path, index=False)
        
        # Create dummy videos to pass check_exists
        for v in ["v1.mp4", "v2.mp4"]:
            with open(os.path.join(tmpdir, v), "w") as f: f.write("")
            
        config = {"csv_path": csv_path, "video_root": tmpdir, "check_exists": True}
        block = ASLMetadataBlock(config)
        
        results = list(block.process())
        assert len(results) == 2
        assert results[0]["gloss"] == "HELLO"
        assert results[1]["video_path"].endswith("v2.mp4")

@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") == "true", reason="Skipping MediaPipe in CI")
def test_process_dummy_video():
    """
    Note: Requires a real valid video file for OpenCV/MediaPipe.
    For this test, we might mock MediaPipe if we don't want to carry video assets.
    """
    # Since MediaPipe is heavy and OS-dependent, we'll keep this skeletal 
    # or skip if no video is provided.
    pass
