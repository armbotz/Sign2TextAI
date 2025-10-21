"""Visualization helpers for ASL pipeline.

Provides draw_landmarks and write_overlay_video utilities.
"""
from __future__ import annotations

import cv2
import numpy as np
from typing import Any, Dict, Iterable


def _draw_landmark_points(frame, points, color=(0,255,0)):
    import math
    h, w = frame.shape[:2]
    for p in points:
        try:
            x_raw = p[0]
            y_raw = p[1]
            if x_raw is None or y_raw is None:
                continue
            if isinstance(x_raw, float) and math.isnan(x_raw):
                continue
            if isinstance(y_raw, float) and math.isnan(y_raw):
                continue

            # If points are normalized (0..1), convert to pixel coords for drawing
            # Do NOT modify the source values - this conversion is only for overlay.
            if 0 <= x_raw <= 1:
                x = int(round(x_raw * w))
            else:
                x = int(round(x_raw))

            if 0 <= y_raw <= 1:
                y = int(round(y_raw * h))
            else:
                y = int(round(y_raw))

            # clamp to image bounds
            x = max(0, min(w - 1, x))
            y = max(0, min(h - 1, y))
            cv2.circle(frame, (x, y), 2, color, -1)
        except Exception:
            # ignore any malformed point
            continue


def draw_landmarks(frame_bgr: Any, result: Dict[str, Any], config: Dict[str, Any] = None) -> Any:
    """Draw landmarks (pose, hands, face) onto frame_bgr in-place and return it."""
    out = frame_bgr.copy()
    # Pose
    pose = result.get("pose")
    if pose is not None:
        # pose may be shape (33,4) or (33,3) or (33,2); handle robustly
        pts = []
        for p in (pose if pose is not None else []):
            if len(p) >= 2:
                x = float(p[0])
                y = float(p[1])
                pts.append((x, y))
        # pts now normalized or absolute depending on upstream
        _draw_landmark_points(out, pts, color=(0,255,0))

    # hands
    left = result.get("left_hand")
    right = result.get("right_hand")
    if left is not None:
        pts = [(float(x), float(y)) for x,y,z in left]
        _draw_landmark_points(out, pts, color=(255,0,0))
    if right is not None:
        pts = [(float(x), float(y)) for x,y,z in right]
        _draw_landmark_points(out, pts, color=(0,0,255))

    # face (many points)
    face = result.get("face")
    if face is not None:
        pts = []
        for p in face:
            if len(p) >= 2:
                pts.append((float(p[0]), float(p[1])))
        _draw_landmark_points(out, pts, color=(0,255,255))

    return out


def write_overlay_video(reader: Iterable, context, config: Dict[str, Any], out_path: str, max_frames: int = None):
    """Run mediapipe on frames from reader and write overlay video to out_path.

    reader yields (idx, ts, frame_bgr)
    """
    from .mp_runner import run_on_frames

    out_path = str(out_path)
    Path = __import__('pathlib').Path
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    # stream-process: iterate frames from reader, run mediapipe via context per frame and write overlays
    # Do not assume reader.width/height reflect actual frames (reader may resize frames).
    # Create VideoWriter lazily after we have the first processed frame so the writer
    # uses the true frame size. Use reader.target_fps if present, otherwise reader.src_fps.
    fps = getattr(reader, 'target_fps', None) or getattr(reader, 'src_fps', config.get('src_fps', 25))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = None

    # local references
    hands = getattr(context, 'hands', None)
    face = getattr(context, 'face', None)
    pose = getattr(context, 'pose', None)

    written = 0
    for idx, ts, frame in reader:
        # ensure writer initialized to match actual frame size
        if out is None:
            h, w = frame.shape[:2]
            out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
        rgb = frame[:, :, ::-1]
        hand_res = hands.process(rgb) if hands is not None else None
        face_res = face.process(rgb) if face is not None else None
        pose_res = pose.process(rgb) if pose is not None else None

        # convert results to same structure as run_on_frames
        # pose
        pose_arr = None
        if getattr(pose_res, 'pose_landmarks', None):
            pose_arr = []
            for p in pose_res.pose_landmarks.landmark:
                vals = [getattr(p, 'x', float('nan')), getattr(p, 'y', float('nan')), getattr(p, 'z', float('nan'))]
                # pose may include visibility; append if present
                if hasattr(p, 'visibility'):
                    vals.append(getattr(p, 'visibility', float('nan')))
                pose_arr.append(vals)

        # hands
        left = None
        right = None
        left_conf = 0.0
        right_conf = 0.0
        handednesses = []
        if getattr(hand_res, 'multi_hand_landmarks', None):
            for lm, hh in zip(hand_res.multi_hand_landmarks, getattr(hand_res, 'multi_handedness', [])):
                label = hh.classification[0].label.lower()
                score = float(hh.classification[0].score)
                arr = [[p.x, p.y, p.z] for p in lm.landmark]
                if label == 'left':
                    left = arr
                    left_conf = score
                else:
                    right = arr
                    right_conf = score
                handednesses.append(label)

        face_arr = None
        if getattr(face_res, 'multi_face_landmarks', None):
            face_arr = [[p.x, p.y, p.z] for p in face_res.multi_face_landmarks[0].landmark]

        # ensure left/right arrays exist with NaNs if missing
        import numpy as np
        def ensure_hand(a):
            if a is None:
                return np.full((21,3), np.nan)
            return np.array(a)

        left_arr = ensure_hand(left)
        right_arr = ensure_hand(right)

        frame_result = {
            'frame_idx': idx,
            'ts': ts,
            'pose': np.array(pose_arr) if pose_arr is not None else None,
            'left_hand': left_arr,
            'right_hand': right_arr,
            'face': np.array(face_arr) if face_arr is not None else None,
            'left_present': not np.isnan(left_arr).all(),
            'right_present': not np.isnan(right_arr).all(),
            'pose_present': False if pose_arr is None else True,
            'face_present': False if face_arr is None else True,
            'left_conf': left_conf,
            'right_conf': right_conf,
            'pose_conf': 1.0 if pose_arr is not None else 0.0,
            'face_conf': 1.0 if face_arr is not None else 0.0,
            'handedness': handednesses,
        }

        over = draw_landmarks(frame, frame_result, config)
        # ensure over shape matches writer dimensions (should, since we used the first frame)
        out.write(over.astype('uint8'))
        written += 1
        if max_frames and written >= max_frames:
            break

    # end for
    if out is not None:
        out.release()
    return out_path