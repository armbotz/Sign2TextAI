
import os
import pathlib
import datetime
import uuid
import json
import platform
import socket
import subprocess
from typing import Any

def ensure_dir(path: str):
    """
    Ensure the directory exists. Create if missing (recursive).
    """
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)

def create_run_dir(config: Any) -> str:
    """
    Create a versioned run directory: system.root/runs/YYYY-MM-DD/job_name_hash
    """
    root = config.system.root
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    
    # Use config name or default
    job_name = getattr(config, "name", "job")
    
    # Generate short hash
    run_hash = str(uuid.uuid4())[:8]
    
    run_dir = os.path.join(root, "runs", date_str, f"{job_name}_{run_hash}")
    
    ensure_dir(run_dir)
    return run_dir

def save_manifest(run_dir: str, config: Any):
    """
    Save run_manifest.json containing config and system info.
    """
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
    except Exception:
        git_hash = "unknown"

    manifest = {
        "config": config.model_dump() if hasattr(config, "model_dump") else str(config),
        "system_info": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "hostname": socket.gethostname(),
            "git_hash": git_hash
        },
        "timestamp": datetime.datetime.now().isoformat()
    }
    
    with open(os.path.join(run_dir, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
