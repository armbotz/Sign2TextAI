import os
import json
import shutil
from pathlib import Path
from typing import Any, Union

class IOManager:
    """
    Handles filesystem operations strictly adhering to the Artifact Store pattern.
    """
    
    @staticmethod
    def create_run_structure(root_dir: str, experiment_name: str, run_id: str) -> str:
        """
        Creates the run directory structure:
            {root_dir}/{experiment_name}/{run_id}/
                checkpoints/
                logs/
                artifacts/
        Returns the absolute path to the run directory.
        """
        base_path = Path(root_dir) / experiment_name / run_id
        
        for subdir in ["checkpoints", "logs", "artifacts"]:
            (base_path / subdir).mkdir(parents=True, exist_ok=True)
            
        return str(base_path)

    @staticmethod
    def get_artifact_path(run_dir: str, artifact_name: str) -> str:
        """Returns the full path for an artifact."""
        return str(Path(run_dir) / "artifacts" / artifact_name)
        
    @staticmethod
    def save_json_atomic(filepath: str, data: Any):
        """
        Saves a dictionary as JSON atomically.
        Pattern: Write -> Flush -> fsync -> Close -> Replace
        """
        filepath = Path(filepath)
        tmp_path = filepath.with_suffix(".tmp")
        
        try:
            with open(tmp_path, "w") as f:
                json.dump(data, f, indent=2)
                f.flush()
                # Ensure write to physical disk
                os.fsync(f.fileno())
                
            # Atomic swap
            os.replace(tmp_path, filepath)
        except Exception as e:
            # Cleanup temp file on failure
            if tmp_path.exists():
                os.remove(tmp_path)
            raise e

    @staticmethod
    def save_text_atomic(filepath: str, content: str):
        """
        Saves string content atomically.
        """
        filepath = Path(filepath)
        tmp_path = filepath.with_suffix(".tmp")
        
        try:
            with open(tmp_path, "w") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, filepath)
        except Exception as e:
            if tmp_path.exists():
                os.remove(tmp_path)
            raise e
