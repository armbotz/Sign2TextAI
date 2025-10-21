"""Configuration helpers for asl_pipeline.

Provides: - load_config(path_or_dict) -> Config
          - effective_parallelism() -> int

Notes:
- Paths are resolved relative to the tools/asl-pipeline folder (execution root)
"""
from __future__ import annotations

import os
import multiprocessing
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import yaml
from pathlib import Path


@dataclass
class Config:
    data_root: str = "data"
    split: str = "train"
    paths: Dict[str, Any] = field(default_factory=dict)
    verbosity: str = "info"  # quiet|info|debug
    limits: Dict[str, Any] = field(default_factory=dict)
    quick_test: bool = False
    decode: Dict[str, Any] = field(default_factory=dict)
    mediapipe: Dict[str, Any] = field(default_factory=dict)
    landmarks: Dict[str, Any] = field(default_factory=dict)
    features: Dict[str, Any] = field(default_factory=dict)
    output: Dict[str, Any] = field(default_factory=dict)
    runtime: Dict[str, Any] = field(default_factory=dict)


def _tools_root() -> Path:
    """Return the path to the tools/asl-pipeline folder (execution relative root)."""
    # assume this file lives in tools/asl-pipeline/libs/asl_pipeline
    return Path(__file__).resolve().parents[2]


def effective_parallelism() -> int:
    """Compute effective parallelism: max(1, cpu_count() - 4)."""
    try:
        cpus = multiprocessing.cpu_count()
    except NotImplementedError:
        cpus = 1
    return max(1, cpus - 4)


def _resolve_out_dir(out_dir: Optional[str]) -> str:
    """Resolve out_dir relative to tools/asl-pipeline as ../../data/keypoints by default."""
    tools_root = _tools_root()
    if out_dir:
        p = Path(out_dir)
        if not p.is_absolute():
            return str((tools_root / out_dir).resolve())
        return str(p)
    # default: ../../data/keypoints relative to tools/asl-pipeline
    default = tools_root.parent / "data" / "keypoints"
    return str(default.resolve())


def load_config(path_or_dict: Any) -> Config:
    """Load a configuration from a YAML path or a dict, apply defaults and resolve paths.

    Args:
        path_or_dict: path to yaml file or a mapping/dict

    Returns:
        Config object with resolved paths
    """
    if isinstance(path_or_dict, (str, Path)):
        with open(path_or_dict, "r", encoding="utf8") as f:
            raw = yaml.safe_load(f) or {}
    elif isinstance(path_or_dict, dict):
        raw = path_or_dict
    else:
        raise TypeError("path_or_dict must be a path or dict")

    cfg = Config()
    # shallow merge known top-level keys
    for k in ("data_root", "split", "verbosity", "quick_test"):
        if k in raw:
            setattr(cfg, k, raw[k])

    # nested dictionaries
    for k in ("paths", "limits", "decode", "mediapipe", "landmarks", "features", "output", "runtime"):
        if k in raw and isinstance(raw[k], dict):
            getattr(cfg, k).update(raw[k])

    # Preserve raw out_dir and also provide a resolved path
    out_dir_raw = cfg.paths.get("out_dir") if cfg.paths else None
    cfg.paths["out_dir"] = out_dir_raw
    cfg.paths["out_dir_resolved"] = _resolve_out_dir(out_dir_raw)

    # expand templated patterns (supports {split}) and any videos_glob (if present)
    tools_root = _tools_root()
    # determine data_root base path
    data_root = cfg.data_root
    data_root_path = Path(data_root)
    if not data_root_path.is_absolute():
        # resolve relative to tools/asl-pipeline (execution root)
        data_root_path = (tools_root / data_root_path).resolve()

    videos_glob = cfg.paths.get("videos_glob")
    if videos_glob:
        # template substitution
        try:
            pattern_rel = videos_glob.format(split=cfg.split)
        except Exception:
            pattern_rel = videos_glob

        # resolve pattern against data_root
        pattern_abs = str((data_root_path / Path(pattern_rel)).resolve())

        import glob

        matches = glob.glob(pattern_abs, recursive=True)
        cfg.paths["videos_list"] = sorted(matches)
        cfg.paths["videos_count"] = len(matches)
        # keep the templated (but not yet absolute) pattern in cfg for display
        cfg.paths["videos_glob"] = pattern_rel

    # labels_csv templating (if present)
    labels_csv = cfg.paths.get("labels_csv")
    if labels_csv:
        try:
            labels_rel = labels_csv.format(split=cfg.split)
        except Exception:
            labels_rel = labels_csv
        cfg.paths["labels_csv"] = labels_rel

    # runtime: add parallelism if not specified
    if "parallelism" not in cfg.runtime:
        cfg.runtime["parallelism"] = effective_parallelism()

    # Landmarks normalization strategy default.
    # 'image' means MediaPipe's normalized image coordinates (x,y in [0,1]) are
    # preserved as-is (no scaling). This is the default and a no-op for raw MP outputs.
    # Any optional derived normalizations (e.g., torso-normalized coords or hand-span
    # scaling) will be implemented later as derived feature transforms (Iteration 10)
    # and will NOT overwrite the raw stored landmark arrays.
    if "normalize" not in cfg.landmarks:
        cfg.landmarks["normalize"] = "image"

    return cfg
