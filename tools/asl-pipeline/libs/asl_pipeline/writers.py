"""Simple writers for frames and sequence rows into Parquet files.

FrameWriter: immediate write of a single frame row into a parquet file (one-row file or append)
SequenceWriter: append a sequence row to sequences.parquet (creates file if missing)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import pandas as pd


class FrameWriter:
    def __init__(self, out_dir: str):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def write_frame(self, table_name: str, row: Dict[str, Any]):
        """Write a single row to a parquet file named <table_name>.parquet inside out_dir.

        If the file exists, append as a new row (read/concat/write). This is simple and
        fine for single-segment immediate writes.
        """
        p = self.out_dir / f"{table_name}.parquet"
        df = pd.DataFrame([row])
        if p.exists():
            existing = pd.read_parquet(p)
            out = pd.concat([existing, df], ignore_index=True)
        else:
            out = df
        out.to_parquet(p, index=False)
        return str(p)


class SequenceWriter:
    def __init__(self, out_path: str):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)

    def append_sequence(self, row: Dict[str, Any]):
        p = self.out_path
        df = pd.DataFrame([row])
        if p.exists():
            existing = pd.read_parquet(p)
            out = pd.concat([existing, df], ignore_index=True)
        else:
            out = df
        out.to_parquet(p, index=False)
        return str(p)
