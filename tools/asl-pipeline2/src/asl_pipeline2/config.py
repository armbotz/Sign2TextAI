from __future__ import annotations
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

@dataclass
class Config:
    data_root: str
    split: str
    paths: Dict[str, str]
    runtime: Dict[str, Any]
    processing: Dict[str, Any]
    
    @property
    def videos_glob_pattern(self) -> str:
        """Returns the resolved glob pattern for input videos."""
        pattern = self.paths['videos_glob'].format(split=self.split)
        return str(Path(self.data_root) / pattern)

    @property
    def output_dir(self) -> Path:
        """Returns the absolute path to the main output directory."""
        return Path(self.paths['out_dir']).resolve()

    @property
    def keypoints_dir(self) -> Path:
        """Returns the directory for parquet files."""
        return self.output_dir / f"{self.split}_video_keypoints"

    @property
    def overlays_dir(self) -> Path:
        """Returns the directory for debug overlays."""
        return self.output_dir / "overlays"

def load_config(path: str) -> Config:
    with open(path, 'r') as f:
        raw = yaml.safe_load(f)
    
    # Resolve data_root relative to the config file location if it's relative
    config_dir = Path(path).parent
    if not Path(raw['data_root']).is_absolute():
        # Assuming data_root is relative to the tools/asl-pipeline2 root (parent of configs)
        # Adjust logic as needed based on where you run from. 
        # If running from tools/asl-pipeline2, data_root="../../data" works.
        pass

    return Config(
        data_root=raw['data_root'],
        split=raw['split'],
        paths=raw['paths'],
        runtime=raw['runtime'],
        processing=raw['processing']
    )
