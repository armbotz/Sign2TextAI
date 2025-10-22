"""Video I/O utilities for ASL pipeline.

Provides:
- probe_video(path) -> (width, height, fps_src, n_frames_est)
- VideoReader(path, target_fps=None, max_width=0) iterator
"""
from __future__ import annotations

import cv2
import os
import time
from pathlib import Path
from typing import Iterator, Tuple, Optional
import numpy as _np
from numpy import ndarray as _ndarray
import tempfile
import json


def _cache_path_for(video_path: Path) -> Path:
    key = f"probe_{video_path.as_posix().replace(':','')}.json"
    return Path(tempfile.gettempdir()) / key


def probe_video(path: str) -> Tuple[int, int, float, int]:
    """Probe a video and return (width, height, fps_src, n_frames_est).

    Uses a tiny cache keyed by file mtime+size to avoid re-probing repeatedly.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    cache_file = _cache_path_for(p)
    stat = p.stat()
    meta = {"mtime": stat.st_mtime, "size": stat.st_size}

    if cache_file.exists():
        try:
            data = json.loads(cache_file.read_text())
            if data.get("meta") == meta:
                return data["width"], data["height"], data["fps"], data["n_frames"]
        except Exception:
            pass

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {p}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    cap.release()

    # write cache
    try:
        cache_file.write_text(json.dumps({
            "meta": meta,
            "width": width,
            "height": height,
            "fps": fps,
            "n_frames": n_frames,
        }))
    except Exception:
        pass

    return width, height, fps, n_frames


class VideoReader:
    """Simple video reader that yields (frame_idx, ts_s, frame_bgr).

    Supports downsampling (target_fps) by duplicating or skipping frames and resizing by max_width.
    """

    def __init__(self, path: str, target_fps: Optional[float] = None, max_width: int = 0):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video {path}")

        self.src_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.src_n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.target_fps = float(target_fps) if target_fps else None
        self.max_width = int(max_width)

        # compute sampling ratio
        if self.target_fps and self.src_fps > 0:
            self.ratio = self.target_fps / self.src_fps
        else:
            self.ratio = 1.0

    def __iter__(self) -> Iterator[Tuple[int, float, _ndarray]]:
        idx = 0
        out_idx = 0
        last_ts = 0.0
        src_fps = self.src_fps if self.src_fps > 0 else 30.0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            ts = idx / src_fps

            # decide whether to yield this frame based on ratio
            if self.ratio == 1.0:
                yield out_idx, ts, self._maybe_resize(frame)
                out_idx += 1
            elif self.ratio < 1.0:
                # need to skip frames: yield when out_idx/target_fps approx
                # compute desired output time for next out_idx
                desired_out_time = out_idx / (self.target_fps or src_fps)
                if ts + 1e-6 >= desired_out_time:
                    yield out_idx, ts, self._maybe_resize(frame)
                    out_idx += 1
            else:
                # ratio > 1 : duplicate frames to reach higher target_fps
                # e.g., ratio=2 -> yield each source frame twice
                times = int(round(self.ratio))
                for _ in range(times):
                    yield out_idx, ts, self._maybe_resize(frame)
                    out_idx += 1

            idx += 1

        self.cap.release()

    def _maybe_resize(self, frame):
        if self.max_width and self.width > self.max_width:
            scale = self.max_width / float(self.width)
            new_w = int(self.width * scale)
            new_h = int(self.height * scale)
            return cv2.resize(frame, (new_w, new_h))
        return frame

    def read_window(self, start_s: float, end_s: float) -> Iterator[Tuple[int, float, _ndarray]]:
        """Yield frames whose timestamps ts in [start_s, end_s]."""
        for idx, ts, frame in self:
            if ts < start_s:
                continue
            if ts > end_s:
                break
            yield idx, ts, frame


def write_video(path: str, frames, fps: float = 25.0):
    """Write frames (BGR numpy arrays) to disk with OpenCV (simple helper)."""
    import numpy as np

    if not frames:
        raise ValueError("no frames to write")
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for f in frames:
        out.write(f.astype("uint8"))
    out.release()