import pytest
import subprocess
import sys
import os
import tempfile
import yaml

def test_sweep_cli_help():
    result = subprocess.run([sys.executable, "scripts/sweep.py", "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "usage:" in result.stdout

def test_sweep_execution():
    """
    Run with a mock manifest.
    """
    manifest_data = [
        {"name": "job1", "config": "config1.yaml"},
        {"name": "job2", "config": "config2.yaml"}
    ]
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(manifest_data, f)
        manifest_path = f.name
        
    try:
        cmd = [sys.executable, "scripts/sweep.py", "--manifest", manifest_path]
        result = subprocess.run(cmd, capture_output=True, text=True)
        assert result.returncode == 0
        # Logging goes to stderr
        assert "Orchestrating 2 jobs" in result.stderr
        assert "Starting Job 1: job1" in result.stderr
        assert "Starting Job 2: job2" in result.stderr
    finally:
        os.remove(manifest_path)
