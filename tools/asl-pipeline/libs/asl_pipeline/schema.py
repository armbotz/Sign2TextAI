"""Parquet schema helpers for ASL pipeline.

Provides pyarrow schema construction for frame rows.
"""
from __future__ import annotations

from typing import Any

try:
    import pyarrow as pa
except Exception:
    pa = None


def frame_row_schema(face_k: int = 468) -> Any:
    """Return a pyarrow schema for a single frame row.

    If pyarrow is not available, return None.
    """
    if pa is None:
        return None

    # helper for fixed-size list of floats
    def fixed_list(base_name: str, length: int, dtype=pa.float32()):
        return (
            pa.field(f"{base_name}_x", pa.list_(dtype, list_size=length)),
            pa.field(f"{base_name}_y", pa.list_(dtype, list_size=length)),
            pa.field(f"{base_name}_z", pa.list_(dtype, list_size=length)),
        )

    fields = []
    # pose: 33
    px, py_f, pz = fixed_list("pose", 33, pa.float16())
    fields.extend([px, py_f, pz])
    fields.append(pa.field("pose_present", pa.bool_()))

    # left/right hands: 21
    lxf, lyf, lzf = fixed_list("lh", 21, pa.float16())
    rxf, ryf, rzf = fixed_list("rh", 21, pa.float16())
    fields.extend([lxf, lyf, lzf, rxf, ryf, rzf])
    fields.append(pa.field("lh_present", pa.bool_()))
    fields.append(pa.field("rh_present", pa.bool_()))
    fields.append(pa.field("lh_score", pa.float32()))
    fields.append(pa.field("rh_score", pa.float32()))

    # face
    fx, fy, fz = fixed_list("face", face_k, pa.float16())
    fields.extend([fx, fy, fz])
    fields.append(pa.field("face_present", pa.bool_()))

    # meta fields
    meta_fields = [
        pa.field("split", pa.string()),
        pa.field("video_name", pa.string()),
        pa.field("video_id", pa.string()),
        pa.field("sentence_id", pa.string()),
        pa.field("segment_idx", pa.int32()),
        pa.field("video_frame_idx", pa.int64()),
        pa.field("segment_frame_idx", pa.int64()),
        pa.field("ts_video_s", pa.float32()),
        pa.field("ts_segment_s", pa.float32()),
        pa.field("width", pa.int32()),
        pa.field("height", pa.int32()),
        pa.field("fps_used", pa.float32()),
        pa.field("norm", pa.string()),
    ]
    fields.extend(meta_fields)

    # confidences
    confs = [
        pa.field("pose_det_conf", pa.float32()),
        pa.field("pose_track_conf", pa.float32()),
        pa.field("hand_det_conf", pa.float32()),
        pa.field("hand_track_conf", pa.float32()),
        pa.field("face_det_conf", pa.float32()),
        pa.field("face_track_conf", pa.float32()),
    ]
    fields.extend(confs)

    return pa.schema(fields)
