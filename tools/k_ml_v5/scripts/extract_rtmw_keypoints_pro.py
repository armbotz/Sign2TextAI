#!/usr/bin/env python3
"""
Professional RTMW Wholebody keypoint extraction for ASL videos.

This script extracts dense per‑frame whole‑body keypoints using the RTMW
(ResT/Triton Multi‑Head WholeBody) model and saves them in a numpy
``.npy`` file for downstream training.  Each output array has shape
``(T, 133, 7)``, where the seven channels per keypoint are:

    [x, y, score, vx, vy, ax, ay]

Coordinates ``x`` and ``y`` are normalized to [0,1] by the original
frame width/height.  ``score`` is the confidence returned by the
detector.  ``vx, vy`` are velocity components between consecutive
frames and ``ax, ay`` are frame‑to‑frame differences of velocity
(acceleration).  Velocity and acceleration are computed only when
the keypoint is visible in both frames – missing joints do not
generate artificial motion.  For additional stability, the script
optionally applies an exponential moving average (EMA) to the x/y
coordinates before derivatives and tracks the same person across
frames when multiple people are detected.

Compared to the baseline extraction provided by the user, this
implementation adds several professional improvements:

 * **Robust person tracking**: selects a person consistently across
   frames based on both mean confidence and proximity to the previous
   center of mass.  This reduces jitter when multiple people appear or
   disappear.

 * **Confidence‑aware derivatives**: velocity and acceleration are
   computed only for joints that are confidently detected in
   consecutive frames.  Points with confidence below ``conf_thresh``
   are treated as missing and do not contribute to motion.

 * **EMA smoothing**: an optional per‑joint exponential moving average
   smooths the x/y trajectories before computing derivatives.  This
   stabilises the extracted features against noisy detections and
   improves real‑time inference.

 * **Fixed‑FPS sampling**: the script can resample videos to a
   consistent frame rate by skipping frames according to the source
   FPS.  This ensures comparable temporal spacing between training and
   inference even when the raw dataset has variable frame rates.  If
   ``--target_fps=0``, all frames are used.

 * **Resizing for speed**: an optional ``--resize_short_side`` allows
   downscaling the input frame to accelerate RTMW inference.  The
   extracted coordinates are mapped back to the original resolution
   before normalizing to [0,1], so the output is independent of the
   resize factor.

The output directory mirrors the dataset split/label hierarchy and
stores one ``.npy`` per video.  A corresponding JSON metadata file
records details for each sample, including the raw and used frame
rates, extraction parameters, and CSV metadata from the original
splits.

Example usage:

    python extract_rtmw_keypoints_pro.py --split train \
        --dataset_root "C:\\ASL_Citizen" \
        --output_root data/keypoints_rtmw_pro \
        --metadata_out data/metadata_rtmw_pro.json \
        --target_fps 30 --ema_alpha 0.25 --conf_thresh 0.2

Sharding is supported via ``--num_shards`` and ``--shard_id``.
"""

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# Suppress extraneous protobuf warnings from onnxruntime/rtmlib
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

from rtmlib import Wholebody
import onnxruntime as ort


# -----------------------------------------------------------------------------
# Helper functions for CSV handling
# -----------------------------------------------------------------------------

def detect_video_and_label_cols(df: pd.DataFrame) -> Tuple[str, str]:
    """Guess which columns of a CSV hold video filenames and labels.

    The function looks for the first column containing ``.mp4`` in any
    entry and assumes that to be the video column.  For labels it
    checks for common column names like ``label``, ``gloss``, ``sign``
    or ``word``, falling back to the first non‑video column.

    Args:
        df: DataFrame loaded from ``splits/*.csv``.
    Returns:
        (video_col, label_col)
    """
    video_col: Optional[str] = None
    for col in df.columns:
        s = df[col].astype(str)
        if s.str.contains(".mp4", na=False).any():
            video_col = col
            break
    if video_col is None:
        video_col = df.columns[-1]

    label_col: Optional[str] = None
    for cand in ["label", "Label", "gloss", "Gloss", "sign", "Sign", "word", "Word"]:
        if cand in df.columns:
            label_col = cand
            break
    if label_col is None:
        for col in df.columns:
            if col == video_col:
                continue
            s = df[col].astype(str)
            mp4_ratio = s.str.contains(".mp4", na=False).mean()
            if mp4_ratio < 0.1:
                label_col = col
                break
    if label_col is None:
        label_col = df.columns[0]
    return video_col, label_col


def load_split_entries(dataset_root: Path, split: str) -> List[Dict[str, Any]]:
    """Load a list of samples from a split CSV.

    Each entry contains the absolute path to the video file, the raw
    filename, the label string, and a dictionary of other CSV fields.

    Args:
        dataset_root: Path to the dataset root containing ``videos`` and ``splits``.
        split: Which split to load ("train", "val" or "test").
    Returns:
        List of sample dictionaries.
    """
    csv_path = dataset_root / "splits" / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    video_col, label_col = detect_video_and_label_cols(df)
    videos_dir = dataset_root / "videos"

    samples: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        video_filename = str(row[video_col])
        label = str(row[label_col])
        video_path = videos_dir / video_filename
        if not video_path.exists():
            print(f"[WARN] Missing video, skipping: {video_path}")
            continue
        row_meta = {str(k): (None if pd.isna(v) else v) for k, v in row.items()}
        samples.append(
            {
                "video_path": video_path,
                "video_filename": video_filename,
                "label": label,
                "csv_meta": row_meta,
            }
        )
    return samples


def sanitize_for_path(name: str) -> str:
    """Return a sanitized string safe for use as a filename or directory.

    Replaces characters disallowed on Windows filesystems (<>:"/\|?*)
    with underscores.
    """
    bad = '<>:"/\\|?*'
    out: List[str] = []
    for ch in str(name):
        out.append("_" if ch in bad else ch)
    return "".join(out)


# -----------------------------------------------------------------------------
# Person selection and tracking
# -----------------------------------------------------------------------------

def _person_center_xy(kpts_xy: np.ndarray, scores: np.ndarray, conf_thresh: float) -> np.ndarray:
    """Compute a robust center for a person.

    Uses only keypoints with a confidence >= ``conf_thresh``.  If none
    are above the threshold, falls back to the mean of all keypoints.
    """
    if kpts_xy.size == 0:
        return np.array([0.0, 0.0], dtype=np.float32)
    good = scores >= conf_thresh
    if good.any():
        return kpts_xy[good].mean(axis=0).astype(np.float32)
    return kpts_xy.mean(axis=0).astype(np.float32)


class PersonTracker:
    """Simple tracker to maintain consistent person selection across frames."""

    def __init__(self, conf_thresh: float = 0.2, center_weight: float = 0.35):
        self.conf_thresh = float(conf_thresh)
        self.center_weight = float(center_weight)
        self.have_prev: bool = False
        # Normalized previous center (x,y) in [0,1]
        self.prev_center: np.ndarray = np.array([0.5, 0.5], dtype=np.float32)

    def select(self, keypoints: Any, scores: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Select one person from multi‑person detections.

        Chooses the person with the lowest cost, where cost is
        ``-mean_score + center_weight * distance_to_prev``.  If no
        detections or scores are unavailable, returns ``None, None``.
        """
        if keypoints is None:
            return None, None
        k_arr = np.asarray(keypoints)
        if k_arr.size == 0:
            return None, None
        # Single person case: (K,C)
        if k_arr.ndim == 2:
            s_arr = None if scores is None else np.asarray(scores)
            if s_arr is not None and s_arr.ndim == 1 and s_arr.shape[0] == k_arr.shape[0]:
                return k_arr.astype(np.float32), s_arr.astype(np.float32)
            return k_arr.astype(np.float32), None
        # Multi‑person: (P,K,C)
        if k_arr.ndim == 3:
            s_arr = None if scores is None else np.asarray(scores)
            P = k_arr.shape[0]
            if s_arr is None or s_arr.ndim != 2 or s_arr.shape[0] != P:
                # fallback: choose the first detection
                return k_arr[0].astype(np.float32), None
            mean_scores = s_arr.mean(axis=1)  # (P,)
            # compute centers in normalized coords
            centers = []
            for p in range(P):
                xy = k_arr[p, :, 0:2].astype(np.float32)
                sc = s_arr[p].astype(np.float32)
                c = _person_center_xy(xy, sc, self.conf_thresh)
                centers.append(c)
            centers = np.stack(centers, axis=0).astype(np.float32)  # (P,2)
            # compute cost: high mean score and low distance to prev
            if self.have_prev:
                d = np.linalg.norm(centers - self.prev_center[None, :], axis=1)  # (P,)
            else:
                d = np.zeros((P,), dtype=np.float32)
            cost = (-mean_scores) + (self.center_weight * d)
            best = int(np.argmin(cost))
            # update prev center
            self.prev_center = centers[best].astype(np.float32)
            self.have_prev = True
            return k_arr[best].astype(np.float32), s_arr[best].astype(np.float32)
        return None, None


# -----------------------------------------------------------------------------
# Extraction core
# -----------------------------------------------------------------------------

NUM_KPTS = 133  # RTMW whole‑body number of keypoints
FEAT_DIM = 7    # x,y,score,vx,vy,ax,ay


def maybe_resize(frame: np.ndarray, short_side: int) -> Tuple[np.ndarray, float, float]:
    """Optionally resize a frame so its shorter side matches ``short_side``.

    Returns the resized frame and scale factors ``sx, sy`` that map
    coordinates from the resized frame back to the original.  If
    ``short_side <= 0`` or the frame is already smaller than the
    target, the original frame and ``(1,1)`` are returned.
    """
    if short_side <= 0:
        return frame, 1.0, 1.0
    h, w = frame.shape[:2]
    if min(h, w) <= short_side:
        return frame, 1.0, 1.0
    if h < w:
        new_h = short_side
        new_w = int(round(w * (short_side / h)))
    else:
        new_w = short_side
        new_h = int(round(h * (short_side / w)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    sx = float(w) / float(new_w)
    sy = float(h) / float(new_h)
    return resized, sx, sy


def extract_video_pro(
    wholebody: Wholebody,
    video_path: Path,
    out_path: Path,
    overwrite: bool,
    target_fps: float,
    conf_thresh: float,
    ema_alpha: float,
    center_weight: float,
    resize_short_side: int,
    min_frames: int,
) -> Optional[Dict[str, Any]]:
    """Extract keypoints and motion features from a single video.

    The function opens the video, optionally resamples it to a target
    frame rate, applies person tracking and smoothing, computes
    derivatives, and writes the resulting ``(T,133,7)`` array to
    ``out_path``.  If the file already exists and ``overwrite`` is
    False, the metadata of the existing file is returned instead.

    Args:
        wholebody: Pre‑initialized RTMW Wholebody detector.
        video_path: Path to the video to process.
        out_path: Path where the output ``.npy`` should be written.
        overwrite: If False and the output file exists, do not
            recompute but return metadata.
        target_fps: Desired sampling rate; use 0 to keep all frames.
        conf_thresh: Confidence threshold for visibility in derivative
            computation.
        ema_alpha: EMA coefficient for smoothing xy before
            derivatives; 0 disables smoothing.
        center_weight: Weight given to distance from previous center
            when choosing a person in multi‑person frames.
        resize_short_side: If >0, resize frames so the shorter side
            equals this value before detection.  Coordinates are
            mapped back to the original resolution.
        min_frames: Minimum number of frames to keep after sampling;
            shorter videos are skipped.

    Returns:
        Dictionary of metadata if extraction succeeded, otherwise None.
    """
    # If file exists and we are not overwriting, return metadata
    if out_path.exists() and not overwrite:
        try:
            arr = np.load(out_path, mmap_mode="r")
            if arr.ndim != 3:
                return None
            return {
                "video_path": str(video_path),
                "npy_path": str(out_path),
                "num_frames": int(arr.shape[0]),
                "num_keypoints": int(arr.shape[1]),
                "feature_dim": int(arr.shape[2]),
                "skipped_existing": True,
            }
        except Exception:
            pass

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARN] Could not open video: {video_path}")
        return None
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps is None or src_fps <= 1e-3:
        src_fps = 30.0

    # Determine stride to achieve desired target_fps
    if target_fps > 0:
        stride = max(1, int(round(src_fps / float(target_fps))))
        used_fps = float(src_fps) / float(stride)
    else:
        stride = 1
        used_fps = float(src_fps)

    tracker = PersonTracker(conf_thresh=conf_thresh, center_weight=center_weight)
    frames_feat: List[np.ndarray] = []

    # State for derivatives and smoothing
    have_prev = False
    prev_xy = np.zeros((NUM_KPTS, 2), dtype=np.float32)
    prev_v = np.zeros((NUM_KPTS, 2), dtype=np.float32)
    prev_vis = np.zeros((NUM_KPTS,), dtype=bool)
    sm_xy = np.zeros((NUM_KPTS, 2), dtype=np.float32)

    frame_index = 0
    kept = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Skip frames according to stride
        if (frame_index % stride) != 0:
            frame_index += 1
            continue
        frame_index += 1

        orig_h, orig_w = frame.shape[:2]
        # Optionally resize for speed
        frame_in, sx, sy = maybe_resize(frame, resize_short_side)
        # Default features for this frame
        feat = np.zeros((NUM_KPTS, FEAT_DIM), dtype=np.float32)

        keypoints, scores = wholebody(frame_in)
        p_kpts, p_scores = tracker.select(keypoints, scores)
        if p_kpts is not None:
            p_kpts = np.asarray(p_kpts, dtype=np.float32)
            if p_scores is None:
                p_scores = np.zeros((p_kpts.shape[0],), dtype=np.float32)
            else:
                p_scores = np.asarray(p_scores, dtype=np.float32)
            # Map coords from resized back to original pixel space
            p_xy = p_kpts[:, 0:2].copy()
            if sx != 1.0 or sy != 1.0:
                p_xy[:, 0] *= float(sx)
                p_xy[:, 1] *= float(sy)
            # Normalize to [0,1]
            if orig_w > 0 and orig_h > 0:
                p_xy[:, 0] /= float(orig_w)
                p_xy[:, 1] /= float(orig_h)
            K = min(NUM_KPTS, p_xy.shape[0])
            feat[:K, 0:2] = p_xy[:K, 0:2]
            feat[:K, 2] = p_scores[:K]

        xy = feat[:, 0:2]
        sc = feat[:, 2]
        vis = sc >= float(conf_thresh)
        # EMA smoothing on xy (in normalized coords)
        if ema_alpha > 0:
            if not have_prev:
                sm_xy = xy.copy()
            else:
                a = float(ema_alpha)
                sm_xy[vis] = (1.0 - a) * sm_xy[vis] + a * xy[vis]
            xy_use = sm_xy
        else:
            xy_use = xy
        v = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        a_arr = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        if have_prev:
            valid = vis & prev_vis
            if valid.any():
                v[valid] = xy_use[valid] - prev_xy[valid]
                # acceleration: current v minus previous v (both valid)
                a_arr[valid] = v[valid] - prev_v[valid]
        # Write derivatives back
        feat[:, 3:5] = v
        feat[:, 5:7] = a_arr
        # Update previous state
        prev_xy = xy_use.copy()
        prev_v = v.copy()
        prev_vis = vis.copy()
        have_prev = True
        frames_feat.append(feat)
        kept += 1

    cap.release()
    # Skip too short videos
    if kept < int(min_frames):
        print(f"[WARN] Too short after sampling ({kept} frames), skipping: {video_path}")
        return None
    out_arr = np.stack(frames_feat, axis=0).astype(np.float32)  # (T,133,7)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, out_arr)
    return {
        "video_path": str(video_path),
        "npy_path": str(out_path),
        "num_frames": int(out_arr.shape[0]),
        "num_keypoints": int(out_arr.shape[1]),
        "feature_dim": int(out_arr.shape[2]),
        "source_fps": float(src_fps),
        "target_fps": float(target_fps),
        "used_stride": int(stride),
        "used_fps": float(used_fps),
        "conf_thresh": float(conf_thresh),
        "ema_alpha": float(ema_alpha),
        "resize_short_side": int(resize_short_side),
        "skipped_existing": False,
    }


# -----------------------------------------------------------------------------
# Command‑line interface and main routine
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command‑line arguments."""
    p = argparse.ArgumentParser(
        description="Professional RTMW keypoint extraction (T,133,7) for ASL videos."
    )
    p.add_argument("--dataset_root", type=str, default=r"C:\\ASL_Citizen",
                   help="Folder containing 'videos' and 'splits'.")
    p.add_argument("--split", type=str, required=True, choices=["train", "val", "test"],
                   help="Which split to extract.")
    p.add_argument("--output_root", type=str, default="data/keypoints_rtmw_pro",
                   help="Base output folder for .npy files.")
    p.add_argument("--metadata_out", type=str, default="data/metadata_rtmw_pro.json",
                   help="Base name for metadata JSON.")
    p.add_argument("--num_shards", type=int, default=1,
                   help="Total number of shards for parallel extraction.")
    p.add_argument("--shard_id", type=int, default=0,
                   help="Index of this shard (0‑based).")
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu", "mps"],
                   help="Device for RTMW/Wholebody inference.")
    p.add_argument("--backend", type=str, default="onnxruntime",
                   choices=["onnxruntime", "opencv", "openvino"],
                   help="Backend for rtmlib Wholebody.")
    p.add_argument("--mode", type=str, default="performance",
                   help="RTMW Wholebody mode (keep 'performance').")
    p.add_argument("--overwrite", action="store_true",
                   help="Recompute keypoints even if .npy already exists.")
    # Professional knobs
    p.add_argument("--target_fps", type=float, default=30.0,
                   help="Resample videos to this fps (0 uses all frames).")
    p.add_argument("--conf_thresh", type=float, default=0.2,
                   help="Visibility threshold for v/a computation and tracking.")
    p.add_argument("--ema_alpha", type=float, default=0.25,
                   help="EMA smoothing coefficient for xy (0 disables).")
    p.add_argument("--center_weight", type=float, default=0.35,
                   help="Weight for distance to previous center in person tracking.")
    p.add_argument("--resize_short_side", type=int, default=0,
                   help="If >0, resize frames so shorter side equals this (0 disables).")
    p.add_argument("--min_frames", type=int, default=8,
                   help="Skip videos shorter than this after sampling.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # Print ONNXRuntime info
    print(f"ONNXRuntime Version: {ort.__version__}")
    print(f"Available Providers: {ort.get_available_providers()}")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        print("[WARN] CUDAExecutionProvider not found; RTMW will run on CPU if available.")

    dataset_root = Path(args.dataset_root)
    output_root = Path(args.output_root) / args.split
    print(f"Dataset root: {dataset_root}")
    print(f"Split: {args.split}")
    print(f"Output root: {output_root}")

    samples = load_split_entries(dataset_root, args.split)
    if not samples:
        print("[ERROR] No valid samples found in CSV.")
        return

    num_samples = len(samples)
    shard_size = int(math.ceil(num_samples / max(1, args.num_shards)))
    start = args.shard_id * shard_size
    end = min(start + shard_size, num_samples)
    shard_samples = samples[start:end]

    print(f"Total samples: {num_samples} | Shard {args.shard_id}/{args.num_shards} -> {len(shard_samples)} samples")

    # Initialize RTMW Wholebody detector
    wholebody = Wholebody(
        mode=str(args.mode),
        backend=str(args.backend),
        device=str(args.device),
    )

    shard_meta: List[Dict[str, Any]] = []
    for sample in tqdm(shard_samples, desc=f"{args.split} shard {args.shard_id}"):
        video_path = sample["video_path"]
        label = str(sample["label"])
        video_filename = sample["video_filename"]
        csv_meta = sample["csv_meta"]
        safe_label = sanitize_for_path(label)
        safe_stem = sanitize_for_path(Path(video_path).stem)
        out_path = output_root / safe_label / f"{safe_stem}.npy"
        meta = extract_video_pro(
            wholebody=wholebody,
            video_path=video_path,
            out_path=out_path,
            overwrite=bool(args.overwrite),
            target_fps=float(args.target_fps),
            conf_thresh=float(args.conf_thresh),
            ema_alpha=float(args.ema_alpha),
            center_weight=float(args.center_weight),
            resize_short_side=int(args.resize_short_side),
            min_frames=int(args.min_frames),
        )
        if meta is None:
            continue
        # Append metadata fields
        meta.update(
            {
                "split": args.split,
                "label": label,
                "label_sanitized": safe_label,
                "video_filename": video_filename,
                "video_relpath": str(Path("videos") / video_filename),
                "num_keypoints_expected": NUM_KPTS,
                "feat_dim_expected": FEAT_DIM,
            }
        )
        for k, v in csv_meta.items():
            mk = f"csv_{k}"
            if mk not in meta:
                meta[mk] = v
        shard_meta.append(meta)

    # Save metadata JSON
    metadata_base = Path(args.metadata_out)
    if args.num_shards == 1:
        meta_path = metadata_base.with_name(f"{metadata_base.stem}_{args.split}{metadata_base.suffix}")
    else:
        meta_path = metadata_base.with_name(
            f"{metadata_base.stem}_{args.split}_shard{args.shard_id}of{args.num_shards}{metadata_base.suffix}"
        )
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(shard_meta, f, indent=2)
    print(f"\nSaved metadata -> {meta_path.resolve()}")
    print(f"Saved keypoints -> {output_root.resolve()}\n")


if __name__ == "__main__":
    main()