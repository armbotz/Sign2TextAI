"""Manifest utilities for ASL pipeline.

Builds a resumable manifest from label CSVs and exposes save/load/update.
"""
from __future__ import annotations

from typing import Optional
import pandas as pd
from pandas.errors import ParserError
from pathlib import Path


def build_manifest(split: str, data_root: str, labels_csv_rel: str) -> pd.DataFrame:
    """Build a manifest DataFrame for a split from a labels CSV.

    labels_csv_rel is a path relative to data_root (can include {split}).
    The labels CSV is expected to have columns: VIDEO_NAME, START_REALIGNED, END_REALIGNED, SENTENCE
    """
    data_root = Path(data_root)
    # If data_root is relative, resolve it relative to the tools/asl-pipeline folder
    tools_root = Path(__file__).resolve().parents[2]
    if not data_root.is_absolute():
        data_root = (tools_root / data_root).resolve()

    csv_path = data_root / labels_csv_rel.format(split=split)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    # Try robust parsing: default CSV, then TSV, then let python engine infer delimiter
    try:
        df = pd.read_csv(csv_path)
    except (ParserError, ValueError):
        try:
            df = pd.read_csv(csv_path, sep='\t', engine='python')
        except (ParserError, ValueError):
            # last resort: let the python engine attempt to infer the delimiter
            df = pd.read_csv(csv_path, sep=None, engine='python')

    # expected columns check
    expected = {"VIDEO_NAME", "START_REALIGNED", "END_REALIGNED", "SENTENCE"}
    if not expected.issubset(set(df.columns)):
        raise ValueError(f"labels CSV missing expected columns: {expected - set(df.columns)}")

    rows = []
    for i, r in df.iterrows():
        video_name = r["VIDEO_NAME"]
        start_s = float(r["START_REALIGNED"])
        end_s = float(r["END_REALIGNED"])
        sentence = r.get("SENTENCE", "")
        # locate video file under data_root/VIDEO_NAME* (search common locations)
        # try val_raw_videos/raw_videos/<video_name>.mp4 and similar
        candidates = list(data_root.rglob(f"**/{video_name}*.mp4"))
        video_path = candidates[0] if candidates else None

        rows.append({
            "VIDEO_NAME": video_name,
            "start_s": start_s,
            "end_s": end_s,
            "sentence_text": sentence,
            "status": "PENDING",
            "video_path": str(video_path) if video_path is not None else "",
        })

    manifest = pd.DataFrame(rows)
    manifest.index.name = "id"
    manifest.reset_index(inplace=True)
    return manifest


def save_manifest(df: pd.DataFrame, path: str):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def load_manifest(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(p)


def update_status(manifest_path: str, row_id: int, status: str, error: Optional[str] = None):
    df = load_manifest(manifest_path)
    if row_id not in df["id"].values:
        raise KeyError(row_id)
    df.loc[df["id"] == row_id, "status"] = status
    if error is not None:
        df.loc[df["id"] == row_id, "error"] = error
    save_manifest(df, manifest_path)
