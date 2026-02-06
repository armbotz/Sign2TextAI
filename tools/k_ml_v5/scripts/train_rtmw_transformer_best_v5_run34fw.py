#!/usr/bin/env python3
"""
train_v7_domain_gap.py

Based on train_rtmw_transformer_best_v6_geometric_fixed.py with
FOUR domain-gap augmentations that close the train→webcam gap:

NEW AUGMENTATIONS:
  1. Speed Jitter     — resample temporal axis by 0.7x-1.3x to handle
                        different signing speeds at webcam time.
  2. Partial Crop     — randomly crop to 40-90% of the sign to teach
                        the model to recognize incomplete signs (webcam
                        buffer often catches only part of a sign).
  3. Idle Padding     — pad signs with idle frames (zero velocity) at
                        start/end to simulate the webcam buffer having
                        non-sign frames mixed in.
  4. Lower Body Mask  — zero out knees/ankles/feet (kpts 13-22) during
                        both training AND validation to match what the
                        webcam inference code does.  Training videos
                        are upper-body, so these keypoints were always
                        low-confidence → effectively zero.  Explicitly
                        masking them ensures exact distribution match.

All other features from v6 are preserved unchanged.
"""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from collections import Counter
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter


# =========================
# 0) CONFIG
# =========================
CONFIG = {
    # Data
    "train_meta": "data/metadata_FINAL_MERGED_train.json",
    "val_meta": "data/metadata_FINAL_MERGED_val.json",

    # Training
    "batch_size": 32,
    "epochs": 1000,
    "max_frames": 128,

    "lr": 3.8e-4,
    "min_lr": 1e-6,
    "weight_decay": 0.1,
    "label_smoothing": 0.1,
    "grad_accum_steps": 1,
    "max_grad_norm": 3.0,

    # Workers
    "num_workers": 8,

    # Model Architecture
    "d_model": 256,
    "n_heads": 8,
    "num_layers": 4,
    "dim_feedforward": 768,
    "dropout": 0.30,

    "input_dropout": 0.20,
    "pooling": "cls",

    # Existing Augmentations
    "geometric_norm": True,
    "seq_norm": True,
    "frame_drop_prob": 0.10,
    "feature_dropout_p": 0.10,
    "feature_noise_std": 0.02,
    "time_mask_p": 0.35,
    "time_mask_max_frac": 0.20,
    "feat_mask_p": 0.35,
    "feat_mask_max_frac": 0.10,

    # Spatial Aug
    "spatial_jitter_p": 0.35,
    "spatial_jitter_std": 0.008,
    "spatial_scale_std": 0.010,
    "rotation_p": 0.50,
    "rotation_degrees": 15.0,

    # Mixup
    "mixup_p": 0.25,
    "mixup_alpha": 0.15,

    # ─── NEW: Domain-Gap Augmentations ────────────────────────────────
    "speed_jitter_p": 0.50,          # probability of speed jitter
    "speed_jitter_lo": 0.70,         # slowest (stretch sign)
    "speed_jitter_hi": 1.30,         # fastest (compress sign)
    "partial_crop_p": 0.40,          # probability of partial crop
    "partial_crop_lo": 0.50,         # keep at least 50% of sign
    "partial_crop_hi": 0.90,         # keep at most 90% of sign
    "idle_pad_p": 0.30,              # probability of idle padding
    "idle_pad_max_frames": 20,       # max idle frames to add
    "lower_body_mask": True,         # always mask lower body kpts
    # ──────────────────────────────────────────────────────────────────

    # System
    "use_weighted_sampler": False,
    "use_class_weights": True,
    "amp": True,
    "amp_dtype": "bf16",
    "seed": 42,
    "early_stop_patience": 150,
    "fail_fast": False,

    # EMA
    "use_ema": True,
    "ema_decay": 0.999,
    "eval_with_ema": True,

    # Validation
    "val_num_clips": 3,
    "val_max_frames_cap": 384,

    # Output
    "output_dir": "checkpoints/rtmw_transformer_v5_run34",
    "run_name": "rtmw_transformer_v5_run34",

    # Diagnostics
    "diagnostics_topk_pairs": 50,
    "diagnostics_topk_per_class": 5,
}

# Lower-body keypoint indices to mask
LOWER_BODY_INDICES = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]


# ----------------- Utils ----------------- #

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 5) -> float:
    k = min(k, logits.size(1))
    topk = logits.topk(k, dim=1).indices
    correct = (topk == targets.unsqueeze(1)).any(dim=1).float().mean().item()
    return float(correct)

def resolve_npy_path(meta_dir: Path, npy_str: str) -> Path:
    p = Path(npy_str)
    if p.is_absolute():
        return p
    project_root = meta_dir.parent
    if len(p.parts) > 0 and p.parts[0] == ".":
        p = Path(*p.parts[1:])
    if len(p.parts) > 0 and p.parts[0].lower() == meta_dir.name.lower():
        return (project_root / p).resolve()
    return (meta_dir / p).resolve()

def num_optimizer_steps(num_batches: int, grad_accum_steps: int) -> int:
    return int(math.ceil(num_batches / max(1, grad_accum_steps)))

def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)

class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        sd = model.state_dict()
        for k, v in sd.items():
            if k not in self.shadow:
                self.shadow[k] = v.detach().clone()
            else:
                if v.is_floating_point():
                    self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=(1.0 - self.decay))
                else:
                    self.shadow[k].copy_(v.detach())

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, d):
        self.shadow = {k: v.detach().clone() for k, v in d.items()}


# ----------------- Dataset ----------------- #

class KeypointDataset(Dataset):
    def __init__(
        self,
        metadata_path,
        label2idx=None,
        max_frames=128,
        train_mode=False,
        seq_norm=True,
        geometric_norm=True,
        frame_drop_prob=0.0,
        feature_dropout_p=0.0,
        feature_noise_std=0.0,
        time_mask_p=0.0,
        time_mask_max_frac=0.2,
        feat_mask_p=0.0,
        feat_mask_max_frac=0.1,
        spatial_jitter_p=0.0,
        spatial_jitter_std=0.0,
        spatial_scale_std=0.0,
        rotation_p=0.0,
        rotation_degrees=0.0,
        # ─── NEW domain-gap params ───
        speed_jitter_p=0.0,
        speed_jitter_lo=0.70,
        speed_jitter_hi=1.30,
        partial_crop_p=0.0,
        partial_crop_lo=0.50,
        partial_crop_hi=0.90,
        idle_pad_p=0.0,
        idle_pad_max_frames=20,
        lower_body_mask=True,
        # ─────────────────────────────
        val_max_frames_cap=384,
        fail_fast=False,
    ):
        self.metadata_path = Path(metadata_path)
        self.meta_dir = self.metadata_path.parent

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            raw_samples = json.load(f)

        self.max_frames = int(max_frames)
        self.val_max_frames_cap = int(val_max_frames_cap)
        self.train_mode = bool(train_mode)

        self.seq_norm = bool(seq_norm)
        self.geometric_norm = bool(geometric_norm)
        self.frame_drop_prob = float(frame_drop_prob)
        self.feature_dropout_p = float(feature_dropout_p)
        self.feature_noise_std = float(feature_noise_std)
        self.time_mask_p = float(time_mask_p)
        self.time_mask_max_frac = float(time_mask_max_frac)
        self.feat_mask_p = float(feat_mask_p)
        self.feat_mask_max_frac = float(feat_mask_max_frac)

        self.spatial_jitter_p = float(spatial_jitter_p)
        self.spatial_jitter_std = float(spatial_jitter_std)
        self.spatial_scale_std = float(spatial_scale_std)
        self.rotation_p = float(rotation_p)
        self.rotation_degrees = float(rotation_degrees)

        # NEW domain-gap params
        self.speed_jitter_p = float(speed_jitter_p)
        self.speed_jitter_lo = float(speed_jitter_lo)
        self.speed_jitter_hi = float(speed_jitter_hi)
        self.partial_crop_p = float(partial_crop_p)
        self.partial_crop_lo = float(partial_crop_lo)
        self.partial_crop_hi = float(partial_crop_hi)
        self.idle_pad_p = float(idle_pad_p)
        self.idle_pad_max_frames = int(idle_pad_max_frames)
        self.lower_body_mask = bool(lower_body_mask)

        self.fail_fast = bool(fail_fast)

        self.samples = []
        missing = 0
        bad = 0

        for s in raw_samples:
            if "npy_path" not in s or "label" not in s:
                bad += 1
                continue
            p = resolve_npy_path(self.meta_dir, s["npy_path"])
            s2 = dict(s)
            s2["npy_path"] = str(p)
            if not p.exists():
                missing += 1
                if self.fail_fast:
                    raise FileNotFoundError(f"Missing npy file: {p}")
                continue
            try:
                arr = np.load(str(p), mmap_mode="r")
                if arr.ndim not in (2, 3):
                    raise ValueError(f"Unexpected ndim={arr.ndim}")
            except Exception:
                bad += 1
                if self.fail_fast:
                    raise
                continue
            self.samples.append(s2)

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid samples in {metadata_path}. missing={missing}, bad={bad}")

        if label2idx is None:
            labels = sorted({s["label"] for s in self.samples})
            self.label2idx = {lab: i for i, lab in enumerate(labels)}
        else:
            self.label2idx = dict(label2idx)

        self.idx2label = {v: k for k, v in self.label2idx.items()}
        self._feature_dim = None

        print(f"[Dataset] {self.metadata_path.name}: kept={len(self.samples)} "
              f"(missing={missing}, bad={bad})")

    def __len__(self):
        return len(self.samples)

    @property
    def num_classes(self):
        return len(self.label2idx)

    @property
    def feature_dim(self):
        if self._feature_dim is None:
            arr = self._load_array_raw(self.samples[0]["npy_path"])
            if arr.ndim == 3:
                self._feature_dim = arr.shape[1] * arr.shape[2]
            else:
                self._feature_dim = arr.shape[1]
        return self._feature_dim

    def _load_array_raw(self, npy_path: str) -> np.ndarray:
        return np.load(npy_path).astype(np.float32)

    def _temporal_sample_train(self, x: np.ndarray) -> np.ndarray:
        T = x.shape[0]
        if T <= self.max_frames:
            return x
        start = np.random.randint(0, T - self.max_frames + 1)
        return x[start : start + self.max_frames]

    def _cap_val_len(self, x: np.ndarray) -> np.ndarray:
        T = x.shape[0]
        cap = max(self.max_frames, self.val_max_frames_cap)
        if T <= cap:
            return x
        idxs = np.linspace(0, T - 1, cap).astype(np.int64)
        return x[idxs]

    # ═══════════════════════════════════════════════════════════════════
    #  NEW: Domain-Gap Augmentations
    # ═══════════════════════════════════════════════════════════════════

    def _recompute_derivatives_3d(self, x3: np.ndarray) -> np.ndarray:
        """Recompute velocity and acceleration from x,y positions.

        Called after temporal resampling (speed jitter) since the
        original v/a values no longer correspond to the new frame rate.
        Uses simple finite differences (matching _spatial_aug_3d style).
        """
        if x3.shape[-1] < 7 or x3.shape[0] < 2:
            return x3
        xy = x3[:, :, 0:2]
        T = x3.shape[0]

        vx = np.zeros_like(xy[:, :, 0])
        vy = np.zeros_like(xy[:, :, 1])
        ax = np.zeros_like(vx)
        ay = np.zeros_like(vy)

        vx[1:] = xy[1:, :, 0] - xy[:-1, :, 0]
        vy[1:] = xy[1:, :, 1] - xy[:-1, :, 1]
        if T >= 3:
            ax[2:] = vx[2:] - vx[1:-1]
            ay[2:] = vy[2:] - vy[1:-1]

        x3[:, :, 3] = vx
        x3[:, :, 4] = vy
        x3[:, :, 5] = ax
        x3[:, :, 6] = ay
        return x3

    def _speed_jitter_3d(self, x3: np.ndarray) -> np.ndarray:
        """Resample temporal axis to simulate different signing speeds.

        A factor < 1.0 compresses the sign (fewer frames = faster).
        A factor > 1.0 stretches it (more frames = slower).
        Uses linear interpolation on x,y,score then recomputes v/a.

        WHY: Your signing speed at the webcam will differ from the
        dataset signers.  This teaches the model to be speed-invariant.
        """
        if not self.train_mode or self.speed_jitter_p <= 0:
            return x3
        if np.random.rand() >= self.speed_jitter_p:
            return x3

        T = x3.shape[0]
        if T < 8:
            return x3

        factor = np.random.uniform(self.speed_jitter_lo, self.speed_jitter_hi)
        new_T = max(8, int(round(T / factor)))  # inverse: faster sign = fewer frames

        indices = np.linspace(0, T - 1, new_T).astype(np.float32)
        idx_floor = np.floor(indices).astype(int)
        idx_ceil = np.minimum(idx_floor + 1, T - 1)
        frac = (indices - idx_floor).reshape(-1, 1, 1).astype(np.float32)

        # Interpolate all channels (x, y, score, vx, vy, ax, ay)
        resampled = x3[idx_floor] * (1.0 - frac) + x3[idx_ceil] * frac
        resampled = resampled.astype(np.float32)

        # Recompute v/a since temporal spacing changed
        resampled = self._recompute_derivatives_3d(resampled)
        return resampled

    def _partial_crop_3d(self, x3: np.ndarray) -> np.ndarray:
        """Random temporal crop to simulate seeing only part of a sign.

        WHY: At webcam time, the sliding window often captures only the
        middle or end of a sign.  The model must learn to recognize
        signs from partial observations.
        """
        if not self.train_mode or self.partial_crop_p <= 0:
            return x3
        if np.random.rand() >= self.partial_crop_p:
            return x3

        T = x3.shape[0]
        if T < 12:
            return x3

        frac = np.random.uniform(self.partial_crop_lo, self.partial_crop_hi)
        crop_len = max(8, int(T * frac))
        if crop_len >= T:
            return x3

        start = np.random.randint(0, T - crop_len + 1)
        return x3[start : start + crop_len]

    def _idle_padding_3d(self, x3: np.ndarray) -> np.ndarray:
        """Pad with idle frames (zero velocity) at start and/or end.

        WHY: The webcam buffer accumulates frames continuously.  When
        inference runs, the buffer contains idle (no-sign) frames
        before and after the actual sign.  Training on padded signs
        teaches the model to ignore this noise.
        """
        if not self.train_mode or self.idle_pad_p <= 0:
            return x3
        if np.random.rand() >= self.idle_pad_p:
            return x3

        T, K, F = x3.shape
        max_pad = min(self.idle_pad_max_frames, T // 2)
        if max_pad < 2:
            return x3

        pad_before = np.random.randint(0, max_pad + 1)
        pad_after = np.random.randint(0, max_pad + 1)

        parts = []
        if pad_before > 0:
            # Repeat first frame with zeroed velocity/acceleration
            idle = np.tile(x3[0:1], (pad_before, 1, 1)).copy()
            idle[:, :, 3:7] = 0.0  # zero v and a
            parts.append(idle)

        parts.append(x3)

        if pad_after > 0:
            # Repeat last frame with zeroed velocity/acceleration
            idle = np.tile(x3[-1:], (pad_after, 1, 1)).copy()
            idle[:, :, 3:7] = 0.0
            parts.append(idle)

        return np.concatenate(parts, axis=0).astype(np.float32)

    def _lower_body_mask_3d(self, x3: np.ndarray) -> np.ndarray:
        """Zero out lower-body keypoints (knees, ankles, feet).

        WHY: Training videos are upper-body only, so these keypoints
        always had low confidence (< 0.2) → effectively zero features.
        At webcam time we explicitly mask them.  Training with the mask
        ensures the model never learns to depend on lower-body data.
        """
        if not self.lower_body_mask:
            return x3
        x3[:, LOWER_BODY_INDICES, :] = 0.0
        return x3

    # ═══════════════════════════════════════════════════════════════════
    #  Existing Augmentations (unchanged from v6)
    # ═══════════════════════════════════════════════════════════════════

    def _frame_dropout(self, x2: np.ndarray) -> np.ndarray:
        if (not self.train_mode) or self.frame_drop_prob <= 0.0:
            return x2
        T = x2.shape[0]
        if T <= 8:
            return x2
        keep = (np.random.rand(T) > self.frame_drop_prob)
        if keep.sum() < 8:
            return x2
        return x2[keep]

    def _seq_norm(self, x2: np.ndarray) -> np.ndarray:
        if not self.seq_norm:
            return x2
        mu = x2.mean(axis=0, keepdims=True)
        sd = x2.std(axis=0, keepdims=True) + 1e-6
        return (x2 - mu) / sd

    def _geometric_norm(self, x3: np.ndarray) -> np.ndarray:
        if not self.geometric_norm:
            return x3
        if x3.ndim != 3 or x3.shape[1] < 7 or x3.shape[2] < 2:
            return x3
        if x3.shape[1] <= 6:
            return x3
        l_sh = x3[:, 5, :2]
        r_sh = x3[:, 6, :2]
        center = (l_sh + r_sh) / 2.0
        x3[..., 0] -= center[:, 0:1]
        x3[..., 1] -= center[:, 1:2]
        return x3

    def _time_mask(self, x2: np.ndarray) -> np.ndarray:
        if (not self.train_mode) or self.time_mask_p <= 0 or np.random.rand() >= self.time_mask_p:
            return x2
        T = x2.shape[0]
        if T < 8:
            return x2
        Lmax = max(1, int(T * self.time_mask_max_frac))
        L = np.random.randint(1, Lmax + 1)
        s = np.random.randint(0, T - L + 1)
        x2[s:s+L, :] = 0.0
        return x2

    def _feat_mask(self, x2: np.ndarray) -> np.ndarray:
        if (not self.train_mode) or self.feat_mask_p <= 0 or np.random.rand() >= self.feat_mask_p:
            return x2
        D = x2.shape[1]
        if D < 16:
            return x2
        Lmax = max(1, int(D * self.feat_mask_max_frac))
        L = np.random.randint(1, Lmax + 1)
        s = np.random.randint(0, D - L + 1)
        x2[:, s:s+L] = 0.0
        return x2

    def _feature_dropout(self, x2: np.ndarray) -> np.ndarray:
        if (not self.train_mode) or self.feature_dropout_p <= 0:
            return x2
        drop = (np.random.rand(x2.shape[1]) < self.feature_dropout_p).astype(np.float32)
        return x2 * (1.0 - drop)

    def _feature_noise(self, x2: np.ndarray) -> np.ndarray:
        if (not self.train_mode) or self.feature_noise_std <= 0:
            return x2
        return x2 + np.random.normal(0.0, self.feature_noise_std, size=x2.shape).astype(np.float32)

    def _spatial_aug_3d(self, x3: np.ndarray) -> np.ndarray:
        if (not self.train_mode) or x3.shape[-1] < 2:
            return x3

        do_rot = (self.rotation_p > 0) and (np.random.rand() < self.rotation_p)
        do_jit = (self.spatial_jitter_p > 0) and (np.random.rand() < self.spatial_jitter_p)

        if not (do_rot or do_jit):
            return x3

        out = x3.copy()
        xy = out[..., 0:2].copy().astype(np.float32)
        center = np.array([0.5, 0.5], dtype=np.float32)

        if do_rot and self.rotation_degrees > 0:
            deg = float(self.rotation_degrees)
            theta = float(np.deg2rad(np.random.uniform(-deg, deg)))
            c, s = float(np.cos(theta)), float(np.sin(theta))
            rot = np.array([[c, -s], [s, c]], dtype=np.float32)
            xy = (xy - center) @ rot + center

        if do_jit:
            sc = np.float32(1.0 + np.random.normal(0.0, float(self.spatial_scale_std)))
            dx = np.float32(np.random.normal(0.0, float(self.spatial_jitter_std)))
            dy = np.float32(np.random.normal(0.0, float(self.spatial_jitter_std)))
            xy = (xy - center) * sc + center
            xy[..., 0] = xy[..., 0] + dx
            xy[..., 1] = xy[..., 1] + dy

        xy[..., 0] = np.clip(xy[..., 0], 0.0, 1.0)
        xy[..., 1] = np.clip(xy[..., 1], 0.0, 1.0)
        out[..., 0:2] = xy

        if out.shape[-1] >= 7:
            vx = np.zeros_like(xy[..., 0], dtype=np.float32)
            vy = np.zeros_like(xy[..., 1], dtype=np.float32)
            ax = np.zeros_like(xy[..., 0], dtype=np.float32)
            ay = np.zeros_like(xy[..., 1], dtype=np.float32)
            if out.shape[0] >= 2:
                vx[1:] = xy[1:, :, 0] - xy[:-1, :, 0]
                vy[1:] = xy[1:, :, 1] - xy[:-1, :, 1]
            if out.shape[0] >= 3:
                ax[2:] = vx[2:] - vx[1:-1]
                ay[2:] = vy[2:] - vy[1:-1]
            out[..., 3] = vx
            out[..., 4] = vy
            out[..., 5] = ax
            out[..., 6] = ay

        return out

    # ═══════════════════════════════════════════════════════════════════
    #  __getitem__ — UPDATED augmentation pipeline
    # ═══════════════════════════════════════════════════════════════════

    def __getitem__(self, idx):
        s = self.samples[idx]
        arr = self._load_array_raw(s["npy_path"])

        if self.train_mode:
            if arr.ndim == 3:
                # ── Phase 1: Domain-gap augmentations (3D, before crop) ──
                arr = self._speed_jitter_3d(arr)     # NEW: vary speed
                arr = self._partial_crop_3d(arr)     # NEW: partial sign
                arr = self._temporal_sample_train(arr)  # crop to max_frames
                arr = self._idle_padding_3d(arr)     # NEW: add idle frames
                # Re-crop in case idle padding exceeded max_frames
                if arr.shape[0] > self.max_frames:
                    arr = self._temporal_sample_train(arr)

                # ── Phase 2: Spatial augmentations (3D) ──
                if arr.shape[1] == 133 and arr.shape[2] == 7:
                    arr = self._spatial_aug_3d(arr)
                    arr = self._lower_body_mask_3d(arr)  # NEW: mask legs

                # ── Phase 3: Geometric norm (3D) ──
                if self.geometric_norm and arr.shape[1] == 133:
                    arr = self._geometric_norm(arr)

                x2 = arr.reshape(arr.shape[0], -1).astype(np.float32)
            else:
                arr = self._temporal_sample_train(arr)
                x2 = arr.astype(np.float32)

            # ── Phase 4: Feature-level augmentations (2D) ──
            x2 = self._frame_dropout(x2)
            x2 = self._seq_norm(x2)
            x2 = self._feature_noise(x2)
            x2 = self._feature_dropout(x2)
            x2 = self._time_mask(x2)
            x2 = self._feat_mask(x2)

        else:
            # ── Validation: no augmentation, only norm + mask ──
            if arr.ndim == 3:
                arr = self._cap_val_len(arr)
                if arr.shape[1] == 133:
                    arr = self._lower_body_mask_3d(arr)  # NEW: mask legs
                if self.geometric_norm and arr.shape[1] == 133:
                    arr = self._geometric_norm(arr)
                x2 = arr.reshape(arr.shape[0], -1).astype(np.float32)
            else:
                x2 = self._cap_val_len(arr.astype(np.float32))

            x2 = self._seq_norm(x2)

        y = self.label2idx[s["label"]]
        return {"x": x2, "y": y, "length": x2.shape[0]}


def collate_fn(batch):
    lengths = [b["length"] for b in batch]
    max_len = max(lengths)
    B = len(batch)
    D = batch[0]["x"].shape[1]

    x = torch.zeros(B, max_len, D, dtype=torch.float32)
    mask = torch.zeros(B, max_len, dtype=torch.bool)
    y = torch.empty(B, dtype=torch.long)

    for i, b in enumerate(batch):
        T = b["x"].shape[0]
        x[i, :T] = torch.from_numpy(b["x"])
        mask[i, :T] = True
        y[i] = b["y"]

    return x, mask, y, torch.tensor(lengths, dtype=torch.long)


# ----------------- Model (unchanged from v6) ----------------- #

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        T = x.size(1)
        if T > self.pe.size(1):
            x = x[:, : self.pe.size(1), :]
            T = self.pe.size(1)
        return x + self.pe[:, :T]

class SignTransformer(nn.Module):
    def __init__(self, input_dim, num_classes, d_model, n_heads, num_layers,
                 dim_feedforward, dropout, input_dropout, max_len, pooling="cls"):
        super().__init__()
        self.pooling = pooling
        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, d_model, kernel_size=5, padding=2),
            nn.BatchNorm1d(d_model), nn.ReLU(), nn.Dropout(input_dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model), nn.ReLU(), nn.Dropout(input_dropout),
        )
        self.pos = PositionalEncoding(d_model, max_len=max_len + 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model)) if pooling == "cls" else None
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)
        if self.cls is not None:
            nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x, mask):
        x = x.permute(0, 2, 1)
        x = self.stem(x)
        x = x.permute(0, 2, 1)
        if self.pooling == "cls":
            B = x.size(0)
            cls_tok = self.cls.expand(B, 1, -1)
            x = torch.cat([cls_tok, x], dim=1)
            cls_mask = torch.ones(B, 1, device=mask.device, dtype=torch.bool)
            mask = torch.cat([cls_mask, mask], dim=1)
        x = self.pos(x)
        key_pad = ~mask
        h = self.encoder(x, src_key_padding_mask=key_pad)
        if self.pooling == "cls":
            pooled = h[:, 0, :]
        else:
            m = mask.unsqueeze(-1).float()
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head(self.drop(pooled))


# ----------------- Scheduler (unchanged) ----------------- #

def make_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps, min_lr, base_lr):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = min_lr + (base_lr - min_lr) * cosine
        return lr / base_lr
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


# ----------------- Train/Eval (unchanged) ----------------- #

def maybe_mixup(x, y, p, alpha):
    if p <= 0 or alpha <= 0 or (np.random.rand() >= p):
        return x, y, None
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    x2 = lam * x + (1.0 - lam) * x[idx]
    y2 = y[idx]
    return x2, y, (y2, lam)

def mixup_loss(criterion, logits, y, mix):
    if mix is None:
        return criterion(logits, y)
    y2, lam = mix
    return lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, y2)

def train_one_epoch(model, loader, optimizer, scaler, criterion, device,
                    grad_accum_steps, scheduler, max_grad_norm, use_amp,
                    amp_dtype, ema, mixup_p, mixup_alpha):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    total_top5 = 0.0
    running_gn = 0.0
    gn_steps = 0

    optimizer.zero_grad(set_to_none=True)
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    device_type = device.type
    accum = 0

    for (x, mask, y, lengths) in loader:
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x_mix, y_main, mix = maybe_mixup(x, y, mixup_p, mixup_alpha)

        with torch.autocast(device_type=device_type, dtype=dtype, enabled=use_amp):
            logits = model(x_mix, mask)
            loss = mixup_loss(criterion, logits, y_main, mix) / grad_accum_steps

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            continue

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        accum += 1
        total_loss += float(loss.item()) * y.size(0) * grad_accum_steps
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total_top5 += topk_accuracy(logits, y, k=5) * y.size(0)
        total += y.size(0)

        if accum >= grad_accum_steps:
            if scaler is not None:
                scaler.unscale_(optimizer)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            running_gn += float(gn) if torch.isfinite(gn) else float("inf")
            gn_steps += 1
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            if scheduler is not None:
                scheduler.step()
            if ema is not None:
                ema.update(model)

    if accum > 0:
        if scaler is not None:
            scaler.unscale_(optimizer)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        running_gn += float(gn) if torch.isfinite(gn) else float("inf")
        gn_steps += 1
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            ema.update(model)

    avg_gn = running_gn / max(1, gn_steps)
    return total_loss / total, correct / total, total_top5 / total, avg_gn


@torch.no_grad()
def evaluate(model, loader, criterion, device, max_frames, num_clips=1, return_preds=False):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    total_top5 = 0.0
    all_y = []
    all_p = []

    for (x, mask, y, lengths) in loader:
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        lengths = lengths.to(device)
        B, Tmax, D = x.shape

        if num_clips <= 1:
            if Tmax > max_frames:
                starts = ((lengths - max_frames).clamp(min=0) // 2).tolist()
                clips = []
                clip_masks = []
                for b in range(B):
                    s = int(starts[b])
                    xb = x[b, s:s+max_frames]
                    mb = mask[b, s:s+max_frames]
                    if xb.shape[0] < max_frames:
                        pad = max_frames - xb.shape[0]
                        xb = torch.cat([xb, torch.zeros(pad, D, device=device)])
                        mb = torch.cat([mb, torch.zeros(pad, device=device, dtype=torch.bool)])
                    clips.append(xb)
                    clip_masks.append(mb)
                x_in = torch.stack(clips)
                m_in = torch.stack(clip_masks)
            else:
                x_in = x
                m_in = mask
            logits = model(x_in, m_in)
        else:
            all_clips = []
            all_masks = []
            for b in range(B):
                L = int(lengths[b].item())
                if L <= max_frames:
                    starts = [0] * num_clips
                else:
                    max_start = L - max_frames
                    if num_clips == 2:
                        starts = [0, max_start]
                    else:
                        starts = np.linspace(0, max_start, num_clips).astype(int).tolist()
                for s_idx in starts:
                    xb = x[b, s_idx:s_idx+max_frames]
                    mb = mask[b, s_idx:s_idx+max_frames]
                    if xb.shape[0] < max_frames:
                        pad = max_frames - xb.shape[0]
                        xb = torch.cat([xb, torch.zeros(pad, D, device=device)])
                        mb = torch.cat([mb, torch.zeros(pad, device=device, dtype=torch.bool)])
                    all_clips.append(xb)
                    all_masks.append(mb)
            x_in = torch.stack(all_clips)
            m_in = torch.stack(all_masks)
            logits_all = model(x_in, m_in)
            C = logits_all.size(1)
            logits = logits_all.view(B, num_clips, C).mean(dim=1)

        loss = criterion(logits, y)
        total_loss += float(loss.item()) * y.size(0)
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total_top5 += topk_accuracy(logits, y, k=5) * y.size(0)
        total += y.size(0)

        if return_preds:
            all_y.append(y.detach().cpu())
            all_p.append(preds.detach().cpu())

    if return_preds:
        yy = torch.cat(all_y).numpy() if all_y else np.zeros((0,), dtype=np.int64)
        pp = torch.cat(all_p).numpy() if all_p else np.zeros((0,), dtype=np.int64)
        return total_loss / total, correct / total, total_top5 / total, yy, pp

    return total_loss / total, correct / total, total_top5 / total


def build_model(cfg, feature_dim, num_classes, device):
    return SignTransformer(
        input_dim=feature_dim, num_classes=num_classes,
        d_model=int(cfg["d_model"]), n_heads=int(cfg["n_heads"]),
        num_layers=int(cfg["num_layers"]), dim_feedforward=int(cfg["dim_feedforward"]),
        dropout=float(cfg["dropout"]), input_dropout=float(cfg["input_dropout"]),
        max_len=int(cfg["max_frames"]), pooling=str(cfg["pooling"]),
    ).to(device)


# ----------------- Diagnostics (unchanged) ----------------- #

def make_confusion_matrix(num_classes, y_true, y_pred):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm

def write_diagnostics(out_dir, idx2label, cm, top_pairs, top_per_class):
    out_dir.mkdir(parents=True, exist_ok=True)
    totals = cm.sum(axis=1)
    correct = np.diag(cm)
    acc = np.divide(correct, np.maximum(1, totals))

    per_rows = []
    for i in range(cm.shape[0]):
        per_rows.append([i, idx2label.get(i, str(i)), int(totals[i]), int(correct[i]), float(acc[i])])
    per_rows.sort(key=lambda r: (r[2], r[4]))
    write_csv(out_dir / "per_class_accuracy.csv",
              ["class_id", "label", "support", "correct", "accuracy"], per_rows)

    pairs = []
    C = cm.shape[0]
    for i in range(C):
        for j in range(C):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), i, j))
    pairs.sort(reverse=True)
    pairs = pairs[:max(1, int(top_pairs))]
    pair_rows = [(idx2label.get(i, str(i)), idx2label.get(j, str(j)), c) for c, i, j in pairs]
    write_csv(out_dir / "top_confusions.csv", ["true_label", "pred_label", "count"], pair_rows)

    perclass_rows = []
    for i in range(C):
        row = cm[i].copy()
        row[i] = 0
        if row.sum() == 0:
            continue
        top_js = np.argsort(-row)[:max(1, int(top_per_class))]
        for j in top_js:
            if row[j] <= 0:
                continue
            perclass_rows.append([idx2label.get(i, str(i)), idx2label.get(j, str(j)),
                                  int(row[j]), int(totals[i]), float(acc[i])])
    write_csv(out_dir / "top_wrong_per_class.csv",
              ["true_label", "pred_label", "count", "true_support", "true_accuracy"], perclass_rows)

    total_samples = int(cm.sum())
    overall_acc = float(correct.sum() / max(1, total_samples))
    mean_class_acc = float(acc.mean()) if C > 0 else 0.0
    worst = sorted([(float(acc[i]), int(totals[i]), i) for i in range(C)])[:20]
    best = sorted([(float(acc[i]), int(totals[i]), i) for i in range(C)], reverse=True)[:20]

    with open(out_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"total_samples: {total_samples}\n")
        f.write(f"overall_top1_acc: {overall_acc:.6f}\n")
        f.write(f"mean_class_acc: {mean_class_acc:.6f}\n\n")
        f.write("worst_20_classes:\n")
        for a, sup, i in worst:
            f.write(f"{a:.6f}\t{sup}\t{idx2label.get(i, str(i))}\n")
        f.write("\nbest_20_classes:\n")
        for a, sup, i in best:
            f.write(f"{a:.6f}\t{sup}\t{idx2label.get(i, str(i))}\n")

    np.save(out_dir / "confusion_matrix.npy", cm)


# ----------------- Args (updated for new config keys) ----------------- #

def parse_args():
    p = argparse.ArgumentParser()
    for k, v in CONFIG.items():
        if isinstance(v, bool):
            p.add_argument(f"--{k}", type=int, default=None)
        else:
            p.add_argument(f"--{k}", type=type(v), default=None)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--diagnose", type=int, default=0)
    p.add_argument("--diagnose_ckpt", type=str, default="")
    p.add_argument("--diagnose_use_ema", type=int, default=1)
    p.add_argument("--diagnose_out_dir", type=str, default="")
    return p.parse_args()

def apply_overrides(cfg, args):
    out = dict(cfg)
    for k in cfg.keys():
        v = getattr(args, k, None)
        if v is None:
            continue
        if isinstance(cfg[k], bool):
            out[k] = bool(int(v))
        else:
            out[k] = v
    return out


# ----------------- Main ----------------- #

def run_diagnose(cfg, ckpt_path, device, use_ema_ckpt, out_override):
    ckpt_path = ckpt_path.strip()
    if not ckpt_path:
        raise RuntimeError("diagnose_ckpt is required.")
    cp = Path(ckpt_path)
    if not cp.exists():
        raise FileNotFoundError(f"diagnose_ckpt not found: {cp}")
    ck = torch.load(str(cp), map_location="cpu")
    label2idx = ck.get("label2idx", None)
    if label2idx is None:
        p = Path(cfg["output_dir"]) / "label2idx.json"
        if p.exists():
            label2idx = json.loads(p.read_text(encoding="utf-8"))
        else:
            raise RuntimeError("Could not find label2idx.")
    ck_cfg = ck.get("config", None)
    if isinstance(ck_cfg, dict):
        merged = dict(cfg)
        merged.update(ck_cfg)
        cfg = merged

    val_ds = KeypointDataset(
        cfg["val_meta"], label2idx=label2idx,
        max_frames=int(cfg["max_frames"]), train_mode=False,
        seq_norm=bool(cfg["seq_norm"]),
        geometric_norm=bool(cfg.get("geometric_norm", True)),
        lower_body_mask=bool(cfg.get("lower_body_mask", True)),
        val_max_frames_cap=int(cfg["val_max_frames_cap"]),
        fail_fast=bool(cfg["fail_fast"]),
    )
    num_workers = int(cfg["num_workers"])
    val_loader = DataLoader(
        val_ds, batch_size=int(cfg["batch_size"]), shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0), collate_fn=collate_fn,
    )
    model = build_model(cfg, val_ds.feature_dim, val_ds.num_classes, device=device)
    use_ema = bool(use_ema_ckpt) and ("ema_state" in ck)
    state = ck["ema_state"] if use_ema else ck["model_state"]
    model.load_state_dict(state, strict=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg["label_smoothing"]))
    val_num_clips = int(cfg["val_num_clips"])
    val_loss, val_acc, val_top5, yy, pp = evaluate(
        model, val_loader, criterion, device,
        max_frames=int(cfg["max_frames"]), num_clips=val_num_clips, return_preds=True,
    )
    cm = make_confusion_matrix(val_ds.num_classes, yy, pp)
    idx2label = {v: k for k, v in label2idx.items()}
    diag_dir = Path(out_override) if out_override.strip() else (Path(cfg["output_dir"]) / "diagnostics")
    diag_dir.mkdir(parents=True, exist_ok=True)
    write_diagnostics(diag_dir, idx2label, cm,
                      top_pairs=int(cfg.get("diagnostics_topk_pairs", 50)),
                      top_per_class=int(cfg.get("diagnostics_topk_per_class", 5)))
    with open(diag_dir / "metrics.txt", "w", encoding="utf-8") as f:
        f.write(f"ckpt: {cp}\nused_ema_state: {use_ema}\n")
        f.write(f"val_loss: {val_loss:.6f}\nval_top1: {val_acc:.6f}\nval_top5: {val_top5:.6f}\n")
    print(f"\n[DIAGNOSE DONE] val_loss={val_loss:.4f}  val_top1={val_acc:.4f}  val_top5={val_top5:.4f}")
    print(f"Saved to: {diag_dir.resolve()}\n")


def main():
    args = parse_args()
    cfg = apply_overrides(CONFIG, args)
    set_seed(int(cfg["seed"]))
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if int(args.diagnose) == 1:
        run_diagnose(cfg, args.diagnose_ckpt, device,
                     bool(int(args.diagnose_use_ema)), args.diagnose_out_dir)
        return

    print("Loading Training Data...")
    train_ds = KeypointDataset(
        cfg["train_meta"],
        max_frames=int(cfg["max_frames"]),
        train_mode=True,
        seq_norm=bool(cfg["seq_norm"]),
        geometric_norm=bool(cfg.get("geometric_norm", True)),
        frame_drop_prob=float(cfg["frame_drop_prob"]),
        feature_dropout_p=float(cfg["feature_dropout_p"]),
        feature_noise_std=float(cfg["feature_noise_std"]),
        time_mask_p=float(cfg["time_mask_p"]),
        time_mask_max_frac=float(cfg["time_mask_max_frac"]),
        feat_mask_p=float(cfg["feat_mask_p"]),
        feat_mask_max_frac=float(cfg["feat_mask_max_frac"]),
        spatial_jitter_p=float(cfg["spatial_jitter_p"]),
        spatial_jitter_std=float(cfg["spatial_jitter_std"]),
        spatial_scale_std=float(cfg["spatial_scale_std"]),
        rotation_p=float(cfg.get("rotation_p", 0.0)),
        rotation_degrees=float(cfg.get("rotation_degrees", 0.0)),
        # NEW domain-gap params
        speed_jitter_p=float(cfg["speed_jitter_p"]),
        speed_jitter_lo=float(cfg["speed_jitter_lo"]),
        speed_jitter_hi=float(cfg["speed_jitter_hi"]),
        partial_crop_p=float(cfg["partial_crop_p"]),
        partial_crop_lo=float(cfg["partial_crop_lo"]),
        partial_crop_hi=float(cfg["partial_crop_hi"]),
        idle_pad_p=float(cfg["idle_pad_p"]),
        idle_pad_max_frames=int(cfg["idle_pad_max_frames"]),
        lower_body_mask=bool(cfg.get("lower_body_mask", True)),
        val_max_frames_cap=int(cfg["val_max_frames_cap"]),
        fail_fast=bool(cfg["fail_fast"]),
    )

    print("Loading Validation Data...")
    val_ds = KeypointDataset(
        cfg["val_meta"],
        label2idx=train_ds.label2idx,
        max_frames=int(cfg["max_frames"]),
        train_mode=False,
        seq_norm=bool(cfg["seq_norm"]),
        geometric_norm=bool(cfg.get("geometric_norm", True)),
        lower_body_mask=bool(cfg.get("lower_body_mask", True)),
        val_max_frames_cap=int(cfg["val_max_frames_cap"]),
        fail_fast=bool(cfg["fail_fast"]),
    )

    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")
    print(f"Classes: {train_ds.num_classes}  Feature dim: {train_ds.feature_dim}")

    train_labels = [train_ds.label2idx[s["label"]] for s in train_ds.samples]
    counts = Counter(train_labels)

    sampler = None
    if bool(cfg["use_weighted_sampler"]):
        print("Using WeightedRandomSampler.")
        weights = torch.tensor([1.0 / counts[y] for y in train_labels], dtype=torch.float32)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    class_weights = None
    if bool(cfg["use_class_weights"]):
        total_c = sum(counts.values())
        w = [total_c / (train_ds.num_classes * max(1, counts.get(c, 1)))
             for c in range(train_ds.num_classes)]
        class_weights = torch.tensor(w, dtype=torch.float32).to(device)

    num_workers = int(cfg["num_workers"])
    pin = (device.type == "cuda")

    train_loader = DataLoader(
        train_ds, batch_size=int(cfg["batch_size"]),
        shuffle=(sampler is None), sampler=sampler,
        num_workers=num_workers, pin_memory=pin,
        persistent_workers=(num_workers > 0),
        collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(cfg["batch_size"]), shuffle=False,
        num_workers=num_workers, pin_memory=pin,
        persistent_workers=(num_workers > 0),
        collate_fn=collate_fn, drop_last=False,
    )

    model = build_model(cfg, train_ds.feature_dim, train_ds.num_classes, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(cfg["label_smoothing"]))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]),
    )

    opt_steps_per_epoch = num_optimizer_steps(len(train_loader), int(cfg["grad_accum_steps"]))
    total_steps = int(cfg["epochs"]) * opt_steps_per_epoch
    warmup_steps = max(10, int(0.05 * total_steps))

    scheduler = make_warmup_cosine_scheduler(
        optimizer, warmup_steps=warmup_steps, total_steps=total_steps,
        min_lr=float(cfg["min_lr"]), base_lr=float(cfg["lr"]),
    )

    use_amp = bool(cfg["amp"]) and (device.type == "cuda")
    amp_dtype = str(cfg["amp_dtype"]).lower()
    if amp_dtype not in ("bf16", "fp16"):
        amp_dtype = "bf16"
    scaler = torch.cuda.amp.GradScaler() if (use_amp and amp_dtype == "fp16") else None

    ema = EMA(model, decay=float(cfg["ema_decay"])) if bool(cfg["use_ema"]) else None

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path("runs") / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir))

    with open(out / "label2idx.json", "w", encoding="utf-8") as f:
        json.dump(train_ds.label2idx, f, indent=2)
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    start_epoch = 1
    best_val_acc = 0.0
    best_epoch = 0
    bad_epochs = 0

    if args.resume:
        rp = Path(args.resume)
        if rp.exists():
            ck = torch.load(str(rp), map_location="cpu")
            model.load_state_dict(ck["model_state"], strict=True)
            optimizer.load_state_dict(ck["optimizer_state"])
            if "scheduler_state" in ck:
                scheduler.load_state_dict(ck["scheduler_state"])
            if ema is not None and "ema_state" in ck:
                ema.load_state_dict(ck["ema_state"])
            start_epoch = int(ck.get("epoch", 0)) + 1
            best_val_acc = float(ck.get("best_val_acc", 0.0))
            best_epoch = int(ck.get("best_epoch", 0))
            bad_epochs = int(ck.get("bad_epochs", 0))
            print(f"[Resume] from {rp} -> epoch {start_epoch}, best_val_acc={best_val_acc:.4f}")

    print("Starting Training...")
    print("TensorBoard: tensorboard --logdir runs")

    val_num_clips = int(cfg["val_num_clips"])
    eval_with_ema = bool(cfg["eval_with_ema"]) and (ema is not None)
    ema_eval_model = None
    if eval_with_ema:
        ema_eval_model = build_model(cfg, train_ds.feature_dim, train_ds.num_classes, device=device)

    for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
        t0 = time.time()
        train_loss, train_acc, train_top5, grad_norm = train_one_epoch(
            model=model, loader=train_loader, optimizer=optimizer,
            scaler=scaler, criterion=criterion, device=device,
            grad_accum_steps=int(cfg["grad_accum_steps"]),
            scheduler=scheduler, max_grad_norm=float(cfg["max_grad_norm"]),
            use_amp=use_amp, amp_dtype=amp_dtype, ema=ema,
            mixup_p=float(cfg.get("mixup_p", 0.0)),
            mixup_alpha=float(cfg.get("mixup_alpha", 0.0)),
        )

        if eval_with_ema:
            ema_eval_model.load_state_dict(ema.state_dict(), strict=True)
            val_loss, val_acc, val_top5 = evaluate(
                ema_eval_model, val_loader, criterion, device,
                max_frames=int(cfg["max_frames"]), num_clips=val_num_clips,
            )
        else:
            val_loss, val_acc, val_top5 = evaluate(
                model, val_loader, criterion, device,
                max_frames=int(cfg["max_frames"]), num_clips=val_num_clips,
            )

        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0

        print(
            f"Epoch {epoch}/{int(cfg['epochs'])} | {dt:.1f}s | lr {lr_now:.2e} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} top5 {train_top5:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} top5 {val_top5:.4f} | "
            f"grad_norm {grad_norm:.3f}"
        )

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("acc/train_top1", train_acc, epoch)
        writer.add_scalar("acc/val_top1", val_acc, epoch)
        writer.add_scalar("acc/train_top5", train_top5, epoch)
        writer.add_scalar("acc/val_top5", val_top5, epoch)
        writer.add_scalar("lr", lr_now, epoch)
        writer.add_scalar("grad_norm", float(grad_norm), epoch)

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "label2idx": train_ds.label2idx,
            "config": cfg,
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
        }
        if ema is not None:
            ckpt["ema_state"] = ema.state_dict()

        torch.save(ckpt, out / "last_model.pt")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            bad_epochs = 0
            ckpt["best_val_acc"] = best_val_acc
            ckpt["best_epoch"] = best_epoch
            ckpt["bad_epochs"] = 0
            torch.save(ckpt, out / "best_model.pt")
            print(f"  -> saved best_model.pt (val_acc={best_val_acc:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= int(cfg["early_stop_patience"]):
                print(f"  -> early stop (best val_acc={best_val_acc:.4f} at epoch {best_epoch})")
                break

    writer.close()
    print(f"\nDone. Best val acc = {best_val_acc:.4f} (epoch {best_epoch})")


if __name__ == "__main__":
    main()