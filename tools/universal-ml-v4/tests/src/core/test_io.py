
import pytest
import os
import shutil
import tempfile
import json
from src.core.io import ensure_dir

def test_create_nested_dir():
    """
    Pass a deep path 'a/b/c'.
    Expect: Directory is created.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        target_dir = os.path.join(tmpdir, "a", "b", "c")
        ensure_dir(target_dir)
        assert os.path.isdir(target_dir)

def test_create_run_dir():
    """
    Test creation of run directory with format runs/YYYY-MM-DD/name_hash.
    """
    from src.core.io import create_run_dir
    from src.core.config import Config, DataConfig
    
    config = Config(data=DataConfig(path="dummy")) # Satisfy required field
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Override system.root to tmpdir
        config.system.root = tmpdir
        # Mocking name attribute if it's not in the model but expected by create_run_dir logic
        # logic says: getattr(config, "name", "job")
        # Config model doesn't have 'name' field, so it will use default "job"
        # If we want to test name, we can't easily assign to Pydantic model if extra=forbid
        # But let's assume default "job" is fine or we can use object
        
        run_dir = create_run_dir(config)
        
        assert os.path.exists(run_dir)
        assert "job" in run_dir
        # Check date structure
        parent = os.path.dirname(run_dir)
        assert len(os.path.basename(parent)) == 10 # YYYY-MM-DD

def test_save_manifest():
    """
    Test manifest creation.
    """
    from src.core.io import save_manifest, ensure_dir
    from src.core.config import Config, DataConfig
    
    config = Config(data=DataConfig(path="dummy"))
    
    with tempfile.TemporaryDirectory() as tmpdir:
        save_manifest(tmpdir, config)
        
        manifest_path = os.path.join(tmpdir, "run_manifest.json")
        assert os.path.exists(manifest_path)
        
        with open(manifest_path, 'r') as f:
            data = json.load(f)
            assert "config" in data
            assert "system_info" in data
