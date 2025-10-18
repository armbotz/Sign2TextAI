"""Segmentation helpers for ASL pipeline.

Plan segments (time windows) for a video based on manifest rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np


@dataclass
class Segment:
    id: int
    video_name: str
    start_s: float
    end_s: float
    sentence_text: str


def plan_segments_for_video(video_name: str, rows: List[Dict[str, Any]], reader, limits: Optional[Dict[str, Any]] = None) -> List[Segment]:
    """Plan segments for video_name based on rows (each row dict contains start_s,end_s,sentence_text).

    reader should provide video duration via src_n / src_fps or other attributes.
    limits: may contain limit_seconds_per_segment (float) which truncates segment length.
    """
    segments: List[Segment] = []
    # determine video duration
    try:
        total_frames = getattr(reader, 'src_n', None)
        fps = getattr(reader, 'src_fps', None)
        duration = total_frames / fps if total_frames and fps else None
    except Exception:
        duration = None

    for i, r in enumerate(rows):
        s = float(r.get('start_s', 0.0))
        e = float(r.get('end_s', s + 1.0))
        # clamp to [0, duration]
        if duration is not None:
            s = max(0.0, min(s, duration))
            e = max(0.0, min(e, duration))
        else:
            s = max(0.0, s)
            e = max(s, e)

        # apply limits
        if limits and limits.get('limit_seconds_per_segment'):
            maxlen = float(limits['limit_seconds_per_segment'])
            if (e - s) > maxlen:
                e = s + maxlen

        seg = Segment(id=i, video_name=video_name, start_s=s, end_s=e, sentence_text=r.get('sentence_text', ''))
        segments.append(seg)

    return segments
