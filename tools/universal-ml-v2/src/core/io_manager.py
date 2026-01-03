import os
from typing import Optional

class IOManager:
    """
    Manages the artifact store hierarchy:
    root/
      experiment_name/
        run_id/
          checkpoints/
          logs/
          artifacts/
    """
    def __init__(self, experiment_name: str, run_id: Optional[str] = None, root_dir: str = "experiments"):
        self.root = root_dir
        self.exp_name = experiment_name
        self.run_id = run_id if run_id else "default_run"
        
        self.run_dir = os.path.join(self.root, self.exp_name, self.run_id)
        self.ckpt_dir = os.path.join(self.run_dir, "checkpoints")
        self.log_dir = os.path.join(self.run_dir, "logs")
        self.artifact_dir = os.path.join(self.run_dir, "artifacts")
        
        self._makedirs()

    def _makedirs(self):
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.artifact_dir, exist_ok=True)
