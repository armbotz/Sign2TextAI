import pytest
import subprocess
import sys
import os
import tempfile
import yaml

def test_sweep_cli_help():
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    result = subprocess.run([sys.executable, "scripts/sweep.py", "--help"], 
                            capture_output=True, text=True, env=env)
    assert result.returncode == 0
    assert "usage:" in result.stdout

def test_sweep_execution():
    """
    Run with a mock manifest.
    """
    # Note: real JobScheduler might fail if jobs aren't valid, 
    # but we check if orchestration starts.
    manifest_data = [
        {"name": "job1", "training": {"lr": 0.01}, "data": {"path": "d"}, "model": {"layers": []}},
    ]
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(manifest_data, f)
        manifest_path = f.name
        
    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = "."
        cmd = [sys.executable, "scripts/sweep.py", "--manifest", manifest_path]
        result = subprocess.run(cmd, capture_output=True, text=True, env=env)
        # Should show orchestration logs
        assert "Starting Job Queue" in result.stderr
    finally:
        os.remove(manifest_path)
