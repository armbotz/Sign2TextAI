import pytest
import subprocess
import sys
import torch
import os
import tempfile
from scripts.train import _setup_reproducibility

def test_cli_invocation():
    """
    Invoke with --help.
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    result = subprocess.run([sys.executable, "scripts/train.py", "--help"], 
                            capture_output=True, text=True, env=env)
    assert result.returncode == 0
    assert "usage:" in result.stdout

def test_seed_setting():
    """
    Verify reproducibility helper.
    """
    _setup_reproducibility(42)
    s1 = torch.initial_seed()
    assert s1 == 42
    
    _setup_reproducibility(123)
    s2 = torch.initial_seed()
    assert s2 == 123

def test_config_loading_via_cli():
    """
    Test loading a config and applying overrides.
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write("data:\n  path: 'dummy'\n  batch_size: 32")
        config_path = f.name
    
    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = "."
        cmd = [
            sys.executable, "scripts/train.py", 
            "--config", config_path,
            "data.batch_size=64"
        ]
        # In this test, it will try to start the runner and likely fail 
        # because of missing loaders, but we check if config loaded.
        result = subprocess.run(cmd, capture_output=True, text=True, env=env)
        # It might have non-zero exit code due to None loaders, but we check logs
        assert "Config loaded" in result.stderr
    finally:
        os.remove(config_path)
