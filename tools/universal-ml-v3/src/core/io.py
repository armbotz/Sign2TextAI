import os
import json
import yaml
from pathlib import Path
from typing import Any, Dict, Union
import datetime

class IOManager:
    """
    Handles file I/O and path management.
    """
    
    @staticmethod
    def ensure_dir(path: Union[str, Path]) -> Path:
        """Creates directory if it doesn't exist."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def save_json(data: Any, path: Union[str, Path]):
        """Saves data to JSON."""
        with open(path, 'w') as f:
            json.dump(data, f, indent=4)

    @staticmethod
    def load_json(path: Union[str, Path]) -> Any:
        """Loads data from JSON."""
        with open(path, 'r') as f:
            return json.load(f)

    @staticmethod
    def get_run_dir(base_dir: str, run_name: str = None) -> Path:
        """
        Generates a versioned run directory: base_dir/runs/YYYY-MM-DD/run_name_HH-MM-SS
        """
        today = datetime.datetime.now().strftime("%Y-%m-%d")
        now = datetime.datetime.now().strftime("%H-%M-%S")
        
        name = run_name if run_name else "run"
        run_dir = Path(base_dir) / "runs" / today / f"{name}_{now}"
        
        IOManager.ensure_dir(run_dir)
        return run_dir
