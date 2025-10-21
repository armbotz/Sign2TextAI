"""Post-processing helpers: normalization (no-op for 'image') and packing frame rows."""
from __future__ import annotations

from typing import Dict, Any, Optional
import numpy as np


def normalize_landmarks(landmarks: Optional[np.ndarray], norm: str = "image") -> Optional[np.ndarray]:
    """Normalize landmarks according to `norm`.

    For norm == "image" we return the input unchanged (MediaPipe already provides
    normalized image coordinates x,y in [0,1]).
    """
    if landmarks is None:
        return None
    if norm == "image":
        # no-op: pass through MP normalized coords
        return landmarks
    # placeholder for future derived normalizations
    return landmarks


def _ensure_len(arr: Optional[np.ndarray], length: int, dims: int = 3) -> list:
    """Return a list of length `length` with entries from arr or NaNs."""
    if arr is None:
        return [float('nan')] * (length * dims)
    a = np.array(arr)
    # flatten to shape (n, dims) if possible
    if a.ndim == 1:
        # maybe a flat list
        a = a.reshape(-1, dims)
    n = a.shape[0]
    out = []
    for i in range(length):
        if i < n:
            vals = [float(x) for x in a[i, :dims]]
            # pad if dims < requested
            if len(vals) < dims:
                vals += [float('nan')] * (dims - len(vals))
        else:
            vals = [float('nan')] * dims
        out.extend(vals)
    return out


def pack_frame_row(result: Dict[str, Any], meta: Dict[str, Any], face_k: int = 468) -> Dict[str, Any]:
    """Pack a single frame result (as produced by mp_runner/run_on_frames) into a flat dict
    suitable for DataFrame/Parquet writing. Preserves MP normalized coords and sets norm='image'.
    """
    # landmarks
    pose = normalize_landmarks(result.get('pose'), norm='image')
    left = normalize_landmarks(result.get('left_hand'), norm='image')
    right = normalize_landmarks(result.get('right_hand'), norm='image')
    face = normalize_landmarks(result.get('face'), norm='image')

    row = {}
    # pose: 33 x,y,z (or x,y,z,v) - we will store x list, y list, z list as flat arrays
    pose_flat = _ensure_len(pose, 33, dims=3)
    # split into x,y,z lists
    row['pose_x'] = pose_flat[0::3]
    row['pose_y'] = pose_flat[1::3]
    row['pose_z'] = pose_flat[2::3]
    row['pose_present'] = bool(result.get('pose_present', False))

    # left hand
    l_flat = _ensure_len(left, 21, dims=3)
    row['lh_x'] = l_flat[0::3]
    row['lh_y'] = l_flat[1::3]
    row['lh_z'] = l_flat[2::3]
    row['lh_present'] = bool(result.get('left_present', False))
    row['lh_score'] = float(result.get('left_conf', 0.0) or 0.0)

    # right hand
    r_flat = _ensure_len(right, 21, dims=3)
    row['rh_x'] = r_flat[0::3]
    row['rh_y'] = r_flat[1::3]
    row['rh_z'] = r_flat[2::3]
    row['rh_present'] = bool(result.get('right_present', False))
    row['rh_score'] = float(result.get('right_conf', 0.0) or 0.0)

    # face
    f_flat = _ensure_len(face, face_k, dims=3)
    row['face_x'] = f_flat[0::3]
    row['face_y'] = f_flat[1::3]
    row['face_z'] = f_flat[2::3]
    row['face_present'] = bool(result.get('face_present', False))

    # meta
    for k in ('split', 'video_name', 'video_id', 'sentence_id', 'segment_idx',
              'video_frame_idx', 'segment_frame_idx', 'ts_video_s', 'ts_segment_s',
              'width', 'height', 'fps_used'):
        row[k] = meta.get(k)
    row['norm'] = 'image'

    # confidences
    row['pose_det_conf'] = float(meta.get('pose_det_conf', 0.0) or 0.0)
    row['pose_track_conf'] = float(meta.get('pose_track_conf', 0.0) or 0.0)
    row['hand_det_conf'] = float(meta.get('hand_det_conf', 0.0) or 0.0)
    row['hand_track_conf'] = float(meta.get('hand_track_conf', 0.0) or 0.0)
    row['face_det_conf'] = float(meta.get('face_det_conf', 0.0) or 0.0)
    row['face_track_conf'] = float(meta.get('face_track_conf', 0.0) or 0.0)

    return row
