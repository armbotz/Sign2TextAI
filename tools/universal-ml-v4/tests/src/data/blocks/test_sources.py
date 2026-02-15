import pytest
import os
import tempfile
from src.data.blocks.sources import FileSourceBlock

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
        # Ensure paths are absolute and sorted
        assert os.path.isabs(results[0]["path"])
        assert results[0]["path"].endswith("file_0.txt")
        assert results[1]["path"].endswith("file_1.txt")
        assert results[2]["path"].endswith("file_2.txt")

def test_empty_directory():
    """
    Point to an empty directory.
    Expect: Yield nothing (empty iterator).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {"path": tmpdir, "glob_pattern": "*.txt"}
        block = FileSourceBlock(config)
        results = list(block.process())
        assert len(results) == 0

def test_glob_filtering():
    """
    Dir has 'a.txt' and 'b.jpg'. Pattern is '*.txt'.
    Expect: Yield only 'a.txt'.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "a.txt"), "w") as f: f.write("a")
        with open(os.path.join(tmpdir, "b.jpg"), "w") as f: f.write("b")
        
        config = {"path": tmpdir, "glob_pattern": "*.txt"}
        block = FileSourceBlock(config)
        results = list(block.process())
        assert len(results) == 1
        assert results[0]["path"].endswith("a.txt")

def test_determinism_check():
    """
    Create files 'b.txt', 'a.txt'. Scan.
    Expect: Yield 'a.txt' then 'b.txt' (Sorted).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "b.txt"), "w") as f: f.write("b")
        with open(os.path.join(tmpdir, "a.txt"), "w") as f: f.write("a")
        
        config = {"path": tmpdir, "glob_pattern": "*.txt"}
        block = FileSourceBlock(config)
        results = list(block.process())
        paths = [os.path.basename(r["path"]) for r in results]
        assert paths == ["a.txt", "b.txt"]

@pytest.mark.skip(reason="Implementation Step 6")
def test_read_v3_schema():
    pass

@pytest.mark.skip(reason="Implementation Step 6")
def test_read_all():
    pass

@pytest.mark.skip(reason="Implementation Step 6")
def test_filter_split():
    pass

@pytest.mark.skip(reason="Implementation Step 6")
def test_memory_mapping():
    pass
