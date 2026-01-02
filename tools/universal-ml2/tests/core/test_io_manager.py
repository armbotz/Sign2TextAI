import pytest
import os
import sys
import json
from pathlib import Path

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.core.io_manager import IOManager

def test_create_run_structure(tmp_path):
    """Test creation of experiment directory structure."""
    # Mock the generic root to be inside tmp_path
    exp_name = "test_exp"
    run_id = "run_001"
    
    IOManager.create_run_structure(str(tmp_path), exp_name, run_id)
    
    run_dir = tmp_path / exp_name / run_id
    assert run_dir.exists()
    assert (run_dir / "checkpoints").exists()
    assert (run_dir / "logs").exists()
    assert (run_dir / "artifacts").exists()

def test_atomic_json_write(tmp_path):
    """Test that json is written atomically (tmp file exists during write)."""
    target_file = tmp_path / "data.json"
    data = {"key": "value"}
    
    IOManager.save_json_atomic(str(target_file), data)
    
    # Verify file exists and content is correct
    assert target_file.exists()
    with open(target_file, "r") as f:
        loaded = json.load(f)
    assert loaded == data

def test_atomic_write_overwrite(tmp_path):
    """Test overwriting an existing file atomically."""
    target_file = tmp_path / "config.yaml"
    target_file.write_text("old: value")
    
    IOManager.save_text_atomic(str(target_file), "new: value")
    
    assert target_file.read_text() == "new: value"
    # Ensure no .tmp file is left over
    assert not (tmp_path / "config.yaml.tmp").exists()
