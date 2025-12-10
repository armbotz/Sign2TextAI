from __future__ import annotations
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

@dataclass
class Config:
    data_root: str
    split: str
    paths: Dict[str, str]
    processing: Dict[str, Any]
    pipeline: List[Dict[str, Any]] = field(default_factory=list)
    outputs: List[Dict[str, Any]] = field(default_factory=list)
    training: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)
    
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
        # Default output dir if not specified in outputs list (legacy support)
        if 'output_dir' in self.paths:
            p = self.paths['output_dir'].format(data_root=self.data_root, split=self.split)
            return Path(p).resolve()
        return Path(self.data_root) / "processed_data"

def load_config(path: str) -> Config:
    with open(path, 'r') as f:
        raw = yaml.safe_load(f)
    
    return Config(
        data_root=raw['data_root'],
        split=raw['split'],
        paths=raw['paths'],
        processing=raw.get('processing', {}),
        pipeline=raw.get('pipeline', []),
        outputs=raw.get('outputs', []),
        training=raw.get('training', {}),
        model=raw.get('model', {})
    )
