from __future__ import annotations
import yaml
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, Optional

@dataclass
class Config:
    data_root: str
    split: str
    paths: Dict[str, str]
    processing: Dict[str, Any]
    training: Dict[str, Any] = None
    model: Dict[str, Any] = None
    
    @property
    def labels_path(self) -> Path:
        p = self.paths['labels_csv'].format(data_root=self.data_root, split=self.split)
        return Path(p).resolve()

    @property
    def raw_keypoints_dir(self) -> Path:
        p = self.paths['raw_keypoints_dir'].format(data_root=self.data_root, split=self.split)
        return Path(p).resolve()

    @property
    def output_dir(self) -> Path:
        p = self.paths['output_dir'].format(data_root=self.data_root, split=self.split)
        return Path(p).resolve()

def load_config(path: str) -> Config:
    with open(path, 'r') as f:
        raw = yaml.safe_load(f)
    
    # Resolve data_root relative to config file if needed
    # Here we assume data_root in yaml is relative to tools/asl-training
    # But for simplicity, let's just use it as is or resolve it.
    
    return Config(
        data_root=raw['data_root'],
        split=raw['split'],
        paths=raw['paths'],
        processing=raw.get('processing', {}),
        training=raw.get('training', {}),
        model=raw.get('model', {})
    )
