import pytest
import os
import tempfile
import pyarrow as pa
import torch
from src.data.blocks.sources import FileSourceBlock, ArrowSourceBlock, LegacyV3SourceBlock

def test_scan_files():
    """
    Point to a temp directory with 3 dummy files.
    Expect: Yield 3 items with correct paths.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create dummy files
        for i in range(3):
            with open(os.path.join(tmpdir, f"file_{i}.txt"), "w") as f:
                f.write("test")
        
        config = {"path": tmpdir, "glob_pattern": "*.txt"}
        block = FileSourceBlock(config)
        
        results = list(block.process())
        assert len(results) == 3
        assert os.path.isabs(results[0]["path"])
        assert results[0]["path"].endswith("file_0.txt")

def test_empty_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {"path": tmpdir, "glob_pattern": "*.txt"}
        block = FileSourceBlock(config)
        results = list(block.process())
        assert len(results) == 0

def test_arrow_source():
    """
    Read arrow file without split filter.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test.arrow")
        table = pa.Table.from_pylist([
            {"keypoints": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "text": "a", "split": "train", "shape": [1, 2, 3]},
            {"keypoints": [7.0, 8.0, 9.0, 0.0, 1.0, 2.0], "text": "b", "split": "val", "shape": [1, 2, 3]}
        ])
        with pa.OSFile(path, 'wb') as f:
            with pa.ipc.new_file(f, table.schema) as writer:
                writer.write_table(table)
        
        config = {"arrow_path": path}
        block = ArrowSourceBlock(config)
        try:
            assert len(block) == 2
            results = list(block.process())
            assert results[0]["text"] == "a"
            assert results[0]["keypoints"].shape == (1, 2, 3)
            assert results[1]["text"] == "b"
        finally:
            block.close()

def test_filter_split():
    """
    Arrow has 'split' col with 'train', 'val'. Config split='train'.
    Expect: Yield only rows where split=='train'.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_split.arrow")
        table = pa.Table.from_pylist([
            {"keypoints": [0.0]*6, "text": "train1", "split": "train", "shape": [1, 2, 3]},
            {"keypoints": [0.0]*6, "text": "val1", "split": "val", "shape": [1, 2, 3]},
            {"keypoints": [0.0]*6, "text": "train2", "split": "train", "shape": [1, 2, 3]}
        ])
        with pa.OSFile(path, 'wb') as f:
            with pa.ipc.new_file(f, table.schema) as writer:
                writer.write_table(table)
        
        config = {"arrow_path": path, "split": "train"}
        block = ArrowSourceBlock(config)
        try:
            assert len(block) == 2
            results = list(block.process())
            texts = [r["text"] for r in results]
            assert "train1" in texts
            assert "train2" in texts
            assert "val1" not in texts
        finally:
            block.close()

def test_legacy_v3_schema():
    """
    Mock a V3 Arrow table.
    Expect: Yields V4 dict.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "legacy.arrow")
        table = pa.Table.from_pylist([
            {"keypoints": [0.1] * (2 * 86 * 3), "text": "legacy", "num_frames": 2}
        ])
        with pa.OSFile(path, 'wb') as f:
            with pa.ipc.new_file(f, table.schema) as writer:
                writer.write_table(table)
        
        config = {"arrow_path": path}
        block = LegacyV3SourceBlock(config)
        try:
            results = list(block.process())
            assert len(results) == 1
            assert results[0]["keypoints"].shape == (2, 86, 3)
            assert results[0]["text"] == "legacy"
        finally:
            block.close()
