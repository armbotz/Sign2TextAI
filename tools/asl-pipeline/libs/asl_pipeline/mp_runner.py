"""MediaPipe runner for ASL pipeline (simple smoke test).

Initializes FaceMesh, Hands, and Pose and runs them on video frames.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
import numpy as np

try:
    import mediapipe as mp
    from mediapipe import solutions as mps
except Exception as e:
    mp = None


@dataclass
class Context:
    hands: Any
    face: Any
    pose: Any


def init_models(config: Optional[Dict[str, Any]] = None, running_mode: str = "VIDEO") -> Context:
    """Initialize MediaPipe models with thresholds and counts.

    Exposes counts: face=1, hands=2, pose=1
    """
    if mp is None:
        raise RuntimeError("mediapipe is not available; install mediapipe to run mp_runner")

    cfg = config or {}
    # thresholds
    min_face = float(cfg.get("min_face", 0.5))
    min_hand = float(cfg.get("min_hand", 0.5))
    min_pose = float(cfg.get("min_pose", 0.5))

    hands = mps.hands.Hands(static_image_mode=False,
                             max_num_hands=2,
                             min_detection_confidence=min_hand,
                             min_tracking_confidence=min_hand)

    face = mps.face_mesh.FaceMesh(static_image_mode=False,
                                   max_num_faces=1,
                                   refine_landmarks=False,
                                   min_detection_confidence=min_face,
                                   min_tracking_confidence=min_face)

    pose = mps.pose.Pose(static_image_mode=False,
                         model_complexity=1,
                         min_detection_confidence=min_pose,
                         min_tracking_confidence=min_pose)

    return Context(hands=hands, face=face, pose=pose)


def _landmarks_to_array(landmarks, dims=3):
    import math
    if not landmarks:
        return None
    # NOTE: MediaPipe returns normalized image coordinates for x,y in [0,1]
    # (and z as relative depth). This function MUST NOT convert them to
    # pixel coordinates by dividing by width/height. Preserve MP's normalized
    # coords exactly. Any derived normalization will be applied later.
    arr = np.array([[getattr(p, "x", math.nan), getattr(p, "y", math.nan), getattr(p, "z", math.nan)][:dims] for p in landmarks])
    return arr


def run_on_frames(frames_iter, context: Context, config: Optional[Dict[str, Any]] = None):
    """Run mediapipe models on frames iterator. Returns list of per-frame dicts.

    frames_iter yields (idx, ts, frame_bgr)
    """
    results = []
    hands = context.hands
    face = context.face
    pose = context.pose

    # collect raw results in-memory so we can apply temporal smoothing/gap-fill
    raw_results = []
    for idx, ts, frame in frames_iter:
        rgb = frame[:, :, ::-1]

        hand_res = hands.process(rgb)
        face_res = face.process(rgb)
        pose_res = pose.process(rgb)

        # pose landmarks
        pose_arr = None
        pose_conf = 0.0
        if getattr(pose_res, "pose_landmarks", None):
            pose_arr = _landmarks_to_array(pose_res.pose_landmarks.landmark, dims=4)
            # pose visibility may be included as 4th dim if available
            pose_conf = 1.0

        # hands: map to left/right
        left = None
        right = None
        left_conf = 0.0
        right_conf = 0.0
        handednesses = []
        if getattr(hand_res, "multi_hand_landmarks", None):
            for lm, hh in zip(hand_res.multi_hand_landmarks, getattr(hand_res, "multi_handedness", [])):
                label = hh.classification[0].label.lower()
                score = float(hh.classification[0].score)
                arr = _landmarks_to_array(lm.landmark, dims=3)
                if label == "left":
                    left = arr
                    left_conf = score
                else:
                    right = arr
                    right_conf = score
                handednesses.append(label)

        # face
        face_arr = None
        face_conf = 0.0
        if getattr(face_res, "multi_face_landmarks", None):
            # take first face
            face_arr = _landmarks_to_array(face_res.multi_face_landmarks[0].landmark, dims=3)
            face_conf = 1.0

        # ensure left and right present as numpy arrays or NaNs
        import numpy as np
        def _ensure_hand(a):
            if a is None:
                return np.full((21, 3), np.nan)
            return a

        left_arr = _ensure_hand(left)
        right_arr = _ensure_hand(right)

        raw_results.append({
            "frame_idx": idx,
            "ts": ts,
            "pose": pose_arr if pose_arr is not None else np.full((33, 4), np.nan),
            "left_hand": left_arr,
            "right_hand": right_arr,
            "face": face_arr if face_arr is not None else np.full((468, 3), np.nan),
            "left_present": not np.isnan(left_arr).all(),
            "right_present": not np.isnan(right_arr).all(),
            "pose_present": not np.isnan(pose_arr).all() if pose_arr is not None else False,
            "face_present": not (face_arr is None),
            "left_conf": left_conf,
            "right_conf": right_conf,
            "pose_conf": pose_conf,
            "face_conf": face_conf,
            "handedness": handednesses,
        })

    # optionally apply EMA smoothing and gap-fill on normalized coords
    cfg = config or {}
    lm_cfg = cfg.get('landmarks', {}) if isinstance(cfg, dict) else {}
    ema_alpha = float(lm_cfg.get('ema_alpha', 0.0) or 0.0)
    gap_k = int(lm_cfg.get('gap_fill_k', 0) or 0)

    def _apply_smoothing_and_gapfill(key, K_expected, dims):
        # build array shape (T, K_expected, dims)
        T = len(raw_results)
        arr = np.full((T, K_expected, dims), np.nan, dtype=np.float32)
        present = np.zeros((T, K_expected), dtype=bool)
        for t, r in enumerate(raw_results):
            a = r.get(key)
            if a is None:
                continue
            a = np.asarray(a, dtype=np.float32)
            n = min(a.shape[0], K_expected)
            arr[t, :n, :a.shape[1]] = a[:n, :]
            present[t, :n] = ~np.isnan(arr[t, :n, 0])

        # gap-fill: if gaps of length <= gap_k, forward/backward fill (linear interpolation)
        if gap_k > 0:
            for k in range(K_expected):
                valid_idx = np.where(present[:, k])[0]
                if valid_idx.size == 0:
                    continue
                # fill short gaps
                all_idx = np.arange(T)
                missing_idx = np.where(~present[:, k])[0]
                # find contiguous missing runs
                if missing_idx.size == 0:
                    continue
                runs = np.split(missing_idx, np.where(np.diff(missing_idx) != 1)[0] + 1)
                for run in runs:
                    if len(run) <= gap_k:
                        left = run[0] - 1
                        right = run[-1] + 1
                        if left >= 0 and right < T and present[left, k] and present[right, k]:
                            # linear interp between left and right
                            for i, tt in enumerate(range(run[0], run[-1] + 1), start=1):
                                frac = i / (len(run) + 1)
                                arr[tt, k, :] = (1 - frac) * arr[left, k, :] + frac * arr[right, k, :]
                                present[tt, k] = True

        # EMA smoothing
        if ema_alpha > 0.0:
            for k in range(K_expected):
                s = None
                for t in range(T):
                    if present[t, k]:
                        if s is None:
                            s = arr[t, k, :].copy()
                        else:
                            s = (ema_alpha * arr[t, k, :] + (1 - ema_alpha) * s)
                        arr[t, k, :] = s

        return arr, present

    T = len(raw_results)
    if T == 0:
        return []

    pose_arrs, pose_pres = _apply_smoothing_and_gapfill('pose', 33, 4)
    lh_arrs, lh_pres = _apply_smoothing_and_gapfill('left_hand', 21, 3)
    rh_arrs, rh_pres = _apply_smoothing_and_gapfill('right_hand', 21, 3)
    face_k = 468
    face_arrs, face_pres = _apply_smoothing_and_gapfill('face', face_k, 3)

    # rebuild results list with smoothed arrays and updated presence
    results = []
    for t, r in enumerate(raw_results):
        results.append({
            'frame_idx': r['frame_idx'],
            'ts': r['ts'],
            'pose': pose_arrs[t],
            'left_hand': lh_arrs[t],
            'right_hand': rh_arrs[t],
            'face': face_arrs[t],
            'left_present': bool(lh_pres[t].any()),
            'right_present': bool(rh_pres[t].any()),
            'pose_present': bool(pose_pres[t].any()),
            'face_present': bool(face_pres[t].any()),
            'left_conf': r.get('left_conf', 0.0),
            'right_conf': r.get('right_conf', 0.0),
            'pose_conf': r.get('pose_conf', 0.0),
            'face_conf': r.get('face_conf', 0.0),
            'handedness': r.get('handedness', []),
        })

    return results
"""Multi-processing runner for ASL pipeline (placeholder - Iteration 4)."""

def run_mp(job_fn, items):
    raise NotImplementedError