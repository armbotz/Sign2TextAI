"""Buffered writers for frames and sequences with partitioning and atomic writes.

FrameWriter buffers rows per partition (split, video_name) until buffer size
reaches roughly `chunk_mb` and then flushes to a parquet file named
`part-<uuid>.parquet` under
  <base_dir>/frames/split=<split>/video_name=<video>/

SequenceWriter writes sequence metadata rows into partitioned files under
  <base_dir>/sequences/split=<split>/part-<uuid>.parquet

Writes are atomic via temp file + os.replace.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Iterable
import os
import uuid
import pandas as pd


class FrameWriter:
    def __init__(self, base_dir: str, chunk_mb: int = 64, compression: str = "zstd"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_mb = max(1, int(chunk_mb))
        self.compression = compression

        # buffers keyed by (split, video_name)
        # value: {'rows': [dict,...], 'size': int, 'table_name': str}
        self._buffers: Dict[tuple, Dict[str, Any]] = {}

    def _get_buf(self, split: str, video_name: str):
        key = (split, video_name)
        if key not in self._buffers:
            self._buffers[key] = {'rows': [], 'size': 0, 'table_name': None}
        return self._buffers[key]

    def _estimate_row_size(self, row: Dict[str, Any]) -> int:
        # cheap heuristic: length of repr of values
        s = 0
        for v in row.values():
            try:
                s += len(repr(v).encode('utf8'))
            except Exception:
                s += 64
        return s

    def write_frame(self, table_name: str, row: Dict[str, Any]):
        """Buffer a single frame row. Flushes partition when buffer exceeds chunk_mb."""
        split = row.get('split', 'val')
        video_name = row.get('video_name', 'unknown')
        buf = self._get_buf(split, video_name)
        if buf['table_name'] is None:
            buf['table_name'] = table_name
        buf['rows'].append(row)
        buf['size'] += self._estimate_row_size(row)

        if buf['size'] >= (self.chunk_mb * 1024 * 1024):
            self._flush_partition(split, video_name)

    def _flush_partition(self, split: str, video_name: str):
        key = (split, video_name)
        buf = self._buffers.get(key)
        if not buf or not buf['rows']:
            return None

        out_dir = self.base_dir / 'frames' / f"split={split}" / f"video_name={video_name}"
        out_dir.mkdir(parents=True, exist_ok=True)

        fname = f"part-{uuid.uuid4().hex}.parquet"
        tmp_path = out_dir / (fname + '.tmp')
        final_path = out_dir / fname

        df = pd.DataFrame(buf['rows'])
        # write to temp file then atomically move
        df.to_parquet(str(tmp_path), index=False)
        os.replace(str(tmp_path), str(final_path))

        # reset buffer
        buf['rows'] = []
        buf['size'] = 0
        buf['table_name'] = None
        return final_path

    def flush_all(self):
        """Flush all buffers to disk."""
        out_paths = []
        for (split, video_name), _ in list(self._buffers.items()):
            p = self._flush_partition(split, video_name)
            if p is not None:
                out_paths.append(p)
        return out_paths

    def close(self):
        self.flush_all()


class SequenceWriter:
    def __init__(self, base_dir: str):
        # accept either a file-like path or directory; normalize to directory
        p = Path(base_dir)
        if p.suffix == '.parquet':
            base = p.parent
        else:
            base = p
        self.base_dir = base
        self.seq_root = self.base_dir / 'sequences'
        self.seq_root.mkdir(parents=True, exist_ok=True)

    def append_sequence(self, row: Dict[str, Any]):
        split = row.get('split', 'val')
        out_dir = self.seq_root / f"split={split}"
        out_dir.mkdir(parents=True, exist_ok=True)

        fname = f"part-{uuid.uuid4().hex}.parquet"
        tmp_path = out_dir / (fname + '.tmp')
        final_path = out_dir / fname

        df = pd.DataFrame([row])
        df.to_parquet(str(tmp_path), index=False)
        os.replace(str(tmp_path), str(final_path))
        return final_path


def write_failure_record(base_dir: str, failure_row: Dict[str, Any]):
    """Append a failure record to base_dir/failures/failures.parquet"""
    base = Path(base_dir)
    failures_dir = base / 'failures'
    failures_dir.mkdir(parents=True, exist_ok=True)
    out_p = failures_dir / 'failures.parquet'
    df_new = pd.DataFrame([failure_row])
    # normalize ids to string for reliable comparison
    new_ids = str(failure_row.get('ids', ''))
    if out_p.exists():
        try:
            existing = pd.read_parquet(out_p)
            # ensure 'ids' column exists as string
            if 'ids' in existing.columns:
                existing_ids = existing['ids'].astype(str)
                # keep rows whose ids differ from the new one (i.e., drop duplicates)
                keep_mask = existing_ids != new_ids
                existing = existing[keep_mask]
            # concatenate the cleaned existing rows with the new (overwriting any previous entry)
            out = pd.concat([existing, df_new], ignore_index=True)
        except Exception:
            out = df_new
    else:
        out = df_new
    out.to_parquet(out_p, index=False)
    return out_p
