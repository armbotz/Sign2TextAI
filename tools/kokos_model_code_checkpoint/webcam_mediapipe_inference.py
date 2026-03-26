#!/usr/bin/env python3
# ── Register pip-installed CUDA/cuDNN DLLs for onnxruntime GPU support ──
import os as _os, sys as _sys
try:
    _site = [p for p in _sys.path if "site-packages" in p and _os.path.isdir(p)][0]
    for _sub in ("nvidia/cudnn/bin", "nvidia/cublas/bin", "nvidia/cuda_runtime/bin"):
        _p = _os.path.join(_site, _sub)
        if _os.path.isdir(_p):
            _os.add_dll_directory(_p)
except (IndexError, OSError):
    pass

"""
inference_app.py — ASL Real-Time Translation v6
With Active Learning Data Collection

FEATURES:
  - Real-time ASL sign detection and classification
  - Manual [S] and auto-detect modes with posture gating
  - Active learning: after each prediction, user confirms or corrects
  - Auto-trims and saves video clips + keypoints for retraining
  - Collected data is ready for training (same .npy format)

DATA COLLECTION FLOW:
  1. User signs → model predicts "HELLO (73%)"
  2. Screen shows: "[Y] correct  [1-5] pick from top5  [T] type  [X] skip"
  3. User confirms or corrects
  4. Saves: video .mp4 + keypoints .npy + metadata JSON
  5. Folder structure: data/collected/{LABEL}/clip_001.mp4 + .npy

KEYS:
    S        — manual START/STOP recording
    Y        — confirm prediction is correct (during review)
    1-5      — select from top-5 predictions (during review)
    T        — type correct label manually (during review)
    X        — skip / don't save (during review)
    Q / ESC  — quit
    R        — reset
    SPACE    — pause
    +/-      — confidence threshold
    C        — clear translation
    D        — debug overlay

Usage:
    python inference_app.py --debug 1
    python inference_app.py --checkpoint "path/to/best_model.pt"
    python inference_app.py --collect_dir "data/collected"
"""

import argparse
import json
import math
import os
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

import mediapipe as mp

# Add asl-data-processing to path
backend_dir = os.path.dirname(os.path.abspath(__file__))
pipeline_dir = os.path.abspath(os.path.join(backend_dir, "..", "asl-data-processing"))
if pipeline_dir not in sys.path:
    sys.path.append(pipeline_dir)

from src.processors.selection import SelectionProcessor
from src.processors.normalization import NormalizationProcessor
from src.processors.kinematics import KinematicsProcessor
from src.processors.geometry import GeometryProcessor
from src.processors.imputation import ImputationProcessor

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_CHECKPOINT = r"G:\PythonProjects\_for_classes\Sign2TextAI\tools\kokos_model_code_checkpoint\checkpoints\popsign_aslcitizen_run1\best_model.pt"
DEFAULT_COLLECT_DIR = r"G:\PythonProjects\_for_classes\Sign2TextAI\tools\kokos_model_code_checkpoint\data\collected"

# ═══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

NUM_KPTS  = 133
FEAT_DIM  = 7
FLAT_DIM  = NUM_KPTS * FEAT_DIM
EMA_ALPHA = 0.25
CONF_THRESH = 0.4
CENTER_WEIGHT = 0.35

HAND_L = list(range(91, 112))
HAND_R = list(range(112, 133))
WRIST_L, WRIST_R = 9, 10
SHOULDER_L, SHOULDER_R = 5, 6
HIP_L, HIP_R = 11, 12
LOWER_BODY = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

HAND_BONES = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),
]

# Colors (BGR)
C_PANEL=(35,35,40); C_GREEN=(80,220,100); C_YELLOW=(50,210,245)
C_GRAY=(130,130,130); C_WHITE=(235,235,235); C_CYAN=(220,195,50)
C_ACCENT=(255,160,50); C_BG=(25,25,25); C_SIGN_BG=(50,40,30)
C_RED=(60,60,220); C_ORANGE=(50,150,255); C_MAG=(200,50,200)
C_BLUE=(200,150,30); C_DARK_GREEN=(50,130,50)


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL (exact match with training code)
# ═══════════════════════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        T = x.size(1)
        if T > self.pe.size(1):
            x = x[:, :self.pe.size(1)]; T = self.pe.size(1)
        return x + self.pe[:, :T]


class SignTransformer(nn.Module):
    def __init__(self, input_dim, num_classes, d_model=256, n_heads=8,
                 num_layers=4, dim_feedforward=768, dropout=0.30,
                 input_dropout=0.20, max_len=128, pooling="cls"):
        super().__init__()
        self.pooling = pooling
        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, d_model, kernel_size=5, padding=2),
            nn.BatchNorm1d(d_model), nn.ReLU(), nn.Dropout(input_dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model), nn.ReLU(), nn.Dropout(input_dropout),
        )
        self.pos = PositionalEncoding(d_model, max_len + 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model)) if pooling == "cls" else None
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)
        if self.cls is not None:
            nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x, mask):
        x = self.stem(x.permute(0, 2, 1)).permute(0, 2, 1)
        if self.pooling == "cls":
            B = x.size(0)
            x = torch.cat([self.cls.expand(B, 1, -1), x], dim=1)
            mask = torch.cat([torch.ones(B, 1, device=mask.device, dtype=torch.bool), mask], dim=1)
        x = self.pos(x)
        h = self.encoder(x, src_key_padding_mask=~mask)
        pooled = h[:, 0] if self.pooling == "cls" else \
                 ((h * mask.unsqueeze(-1).float()).sum(1) / mask.unsqueeze(-1).float().sum(1).clamp(1))
        return self.head(self.drop(pooled))


# ═══════════════════════════════════════════════════════════════════════════════
#  PERSON TRACKER
# ═══════════════════════════════════════════════════════════════════════════════

class PersonTracker:
    def __init__(self):
        self.have_prev = False
        self.prev_center = np.array([0.5, 0.5], dtype=np.float32)

    def reset(self):
        self.have_prev = False
        self.prev_center[:] = 0.5

    def select(self, keypoints, scores):
        if keypoints is None: return None, None
        k = np.asarray(keypoints)
        if k.size == 0: return None, None
        if k.ndim == 2:
            s = np.asarray(scores) if scores is not None else None
            if s is not None and s.ndim == 1 and s.shape[0] == k.shape[0]:
                return k.astype(np.float32), s.astype(np.float32)
            return k.astype(np.float32), None
        if k.ndim == 3:
            s = np.asarray(scores) if scores is not None else None
            P = k.shape[0]
            if s is None or s.ndim != 2 or s.shape[0] != P:
                return k[0].astype(np.float32), None
            ms = s.mean(axis=1)
            centers = []
            for p in range(P):
                xy = k[p, :, 0:2].astype(np.float32)
                g = s[p] >= CONF_THRESH
                centers.append(xy[g].mean(0) if g.any() else xy.mean(0))
            centers = np.stack(centers).astype(np.float32)
            d = np.linalg.norm(centers - self.prev_center[None], axis=1) if self.have_prev else np.zeros(P)
            best = int(np.argmin(-ms + CENTER_WEIGHT * d))
            self.prev_center = centers[best]; self.have_prev = True
            return k[best].astype(np.float32), s[best].astype(np.float32)
        return None, None


# ═══════════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTOR
# ═══════════════════════════════════════════════════════════════════════════════

class FrameFeatureExtractor:
    def __init__(self):
        self.have_prev = False
        
        # Initialize processors exactly as they run in the training pipeline
        self.selection = SelectionProcessor({})
        self.imputation = ImputationProcessor({})
        self.normalization = NormalizationProcessor({'method': 'rotation_agnostic'})
        self.kinematics = KinematicsProcessor({'compute_acceleration': True})
        self.geometry = GeometryProcessor({})
        
        self.window = deque(maxlen=400) # Store un-processed raw landmarks for the whole segment

    def reset(self):
        self.have_prev = False
        self.window.clear()

    def process(self, mp_results, fw, fh):
        """
        Stores MediaPipe results. Features are only processed at the segment level 
        since Kinematics requires temporal context.
        """
        if mp_results is None:
            return np.zeros((NUM_KPTS, FEAT_DIM), dtype=np.float32) # Fallback / Mock
            
        # Parse mediapipe results into a (543, 4) array: [x, y, z, visibility]
        pts = np.zeros((543, 4), dtype=np.float32)
        
        # 1. Pose (33)
        if mp_results.pose_landmarks:
            for i, lm in enumerate(mp_results.pose_landmarks.landmark):
                pts[i] = [lm.x, lm.y, lm.z, getattr(lm, 'visibility', 1.0)]
                
        # 2. Face (468) -> offset by 33
        if mp_results.face_landmarks:
            for i, lm in enumerate(mp_results.face_landmarks.landmark):
                pts[33 + i] = [lm.x, lm.y, lm.z, 1.0]
                
        # 3. Left Hand (21) -> offset by 33+468=501
        if mp_results.left_hand_landmarks:
            for i, lm in enumerate(mp_results.left_hand_landmarks.landmark):
                pts[501 + i] = [lm.x, lm.y, lm.z, 1.0]
                
        # 4. Right Hand (21) -> offset by 522
        if mp_results.right_hand_landmarks:
            for i, lm in enumerate(mp_results.right_hand_landmarks.landmark):
                pts[522 + i] = [lm.x, lm.y, lm.z, 1.0]
                
        self.window.append(pts)
        
        # Return a mock array for the visualizer / SignSpotter to use
        # (Since SignSpotter expects 133 RTMPose points, we must map them for the motion detector)
        spot_feat = np.zeros((133, 7), dtype=np.float32)
        spot_feat[9, :2] = pts[501, :2] # L Wrist
        spot_feat[9, 2] = pts[501, 3]   # L Wrist Vis
        spot_feat[10, :2] = pts[522, :2] # R Wrist
        spot_feat[10, 2] = pts[522, 3]   # R Wrist Vis
        spot_feat[5, :2] = pts[11, :2]   # L Shoulder
        spot_feat[5, 2] = pts[11, 3]
        spot_feat[6, :2] = pts[12, :2]   # R Shoulder
        spot_feat[6, 2] = pts[12, 3]
        spot_feat[11, :2] = pts[23, :2]  # L Hip
        spot_feat[11, 2] = pts[23, 3]
        spot_feat[12, :2] = pts[24, :2]  # R Hip
        spot_feat[12, 2] = pts[24, 3]
        return spot_feat


# ═══════════════════════════════════════════════════════════════════════════════
#  PREPROCESSING + CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_segment(fe_instance, max_frames, cap=384):
    """
    Executes the formal data pipeline directly on the buffered MediaPipe sequence.
    Returns: flattened normalized temporal features ready for the Model.
    """
    raw_seq = np.stack(list(fe_instance.window), axis=0) # (T, 543, 4)
    if len(raw_seq) == 0: return None
    
    T = raw_seq.shape[0]; mx = max(max_frames, cap)
    if T > mx: 
        raw_seq = raw_seq[np.linspace(0, T - 1, mx).astype(np.int64)]
        
    data = {'keypoints': raw_seq}
    
    # 1. Pipeline Execution
    data = fe_instance.imputation.process(data)
    data = fe_instance.selection.process(data)
    data = fe_instance.normalization.process(data)
    data = fe_instance.kinematics.process(data)
    data = fe_instance.geometry.process(data)
    
    # 2. Extract final features: coords (xy), kinematics, geometry
    coords = data['coords_2d']
    kinematics = data['kinematics']
    geometry = data['geometry']
    
    f1 = coords.reshape(coords.shape[0], -1)
    f2 = kinematics.reshape(kinematics.shape[0], -1)
    f3 = geometry.reshape(geometry.shape[0], -1)
    
    combined = np.concatenate([f1, f2, f3], axis=1) # (T, Final_Dim)
    
    mu = combined.mean(0, keepdims=True)
    sd = combined.std(0, keepdims=True) + 1e-6
    return (combined - mu) / sd


def classify_segment(model, fe_instance, mf, dev, nc, cap=384, clips=3, debug=False):
    # we don't know T0 until we calculate x2
    x2 = preprocess_segment(fe_instance, mf, cap)
    if x2 is None: return torch.zeros(nc, device=dev)
    T, D = x2.shape
    if debug:
        print(f"    [DEBUG] {T0}->{T}f, dim={D}")

    if T <= mf:
        xt = torch.from_numpy(x2).unsqueeze(0).to(dev)
        mt = torch.ones(1, T, dtype=torch.bool, device=dev)
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            return torch.softmax(model(xt, mt), -1)[0]

    ms = T - mf
    starts = np.linspace(0, ms, clips).astype(int).tolist() if clips > 2 else \
             ([ms // 2] if clips == 1 else [0, ms])
    cx, cm = [], []
    for s in starts:
        c = x2[s:s + mf]; cl = c.shape[0]
        if cl < mf:
            c = np.concatenate([c, np.zeros((mf - cl, D), np.float32)])
            m = np.zeros(mf, bool); m[:cl] = True
        else: m = np.ones(mf, bool)
        cx.append(c); cm.append(m)
    xb = torch.from_numpy(np.stack(cx)).to(dev)
    mb = torch.from_numpy(np.stack(cm)).to(dev)
    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
        return torch.softmax(model(xb, mb), -1).mean(0)


# ═══════════════════════════════════════════════════════════════════════════════
#  SIGN SPOTTER v5 (posture-gated + manual + frame buffering)
# ═══════════════════════════════════════════════════════════════════════════════

class SignSpotter:
    IDLE = "idle"; SIGNING = "signing"; COOLDOWN = "cooldown"; MANUAL = "manual"

    def __init__(self, start_threshold=0.008, stop_threshold=0.003,
                 stop_patience=5, min_sign_frames=8, max_sign_frames=70,
                 pre_frames=4, cooldown_frames=12, disp_window=5, min_hand_kpts=5):
        self.start_threshold = float(start_threshold)
        self.stop_threshold = float(stop_threshold)
        self.stop_patience = int(stop_patience)
        self.min_sign_frames = int(min_sign_frames)
        self.max_sign_frames = int(max_sign_frames)
        self.pre_frames = int(pre_frames)
        self.cooldown_frames = int(cooldown_frames)
        self.disp_window = int(disp_window)
        self.min_hand_kpts = int(min_hand_kpts)

        self.state = self.IDLE
        self._feat_buf: List[np.ndarray] = []
        self._frame_buf: List[np.ndarray] = []   # raw BGR frames for video saving
        self._low_count = 0; self._cd_count = 0
        self._recent_feat: deque = deque(maxlen=pre_frames + 1)
        self._recent_frame: deque = deque(maxlen=pre_frames + 1)
        self._prev_wrist = None
        self._disp_hist: deque = deque(maxlen=disp_window)
        self.dbg_motion = 0.0
        self.dbg_hands_raised = False
        self.dbg_hands_visible = False

    def reset(self):
        self.state = self.IDLE
        self._feat_buf.clear(); self._frame_buf.clear()
        self._low_count = 0; self._cd_count = 0
        self._recent_feat.clear(); self._recent_frame.clear()
        self._prev_wrist = None; self._disp_hist.clear()

    def _wrist_xy(self, feat):
        return np.array([feat[WRIST_L, 0], feat[WRIST_L, 1],
                         feat[WRIST_R, 0], feat[WRIST_R, 1]], np.float32)

    def _motion(self):
        return float(np.mean(list(self._disp_hist))) if len(self._disp_hist) >= 2 else 0.0

    def _hands_raised(self, feat):
        sh_y = (feat[SHOULDER_L, 1] + feat[SHOULDER_R, 1]) / 2.0
        hp_y = (feat[HIP_L, 1] + feat[HIP_R, 1]) / 2.0
        mid = (sh_y + hp_y) / 2.0 if (feat[HIP_L, 2] >= CONF_THRESH or
               feat[HIP_R, 2] >= CONF_THRESH) else sh_y + 0.15
        return ((feat[WRIST_L, 2] >= CONF_THRESH and feat[WRIST_L, 1] < mid) or
                (feat[WRIST_R, 2] >= CONF_THRESH and feat[WRIST_R, 1] < mid))

    def _hands_visible(self, feat):
        lv = sum(1 for i in HAND_L if feat[i, 2] >= CONF_THRESH)
        rv = sum(1 for i in HAND_R if feat[i, 2] >= CONF_THRESH)
        return max(lv, rv) >= self.min_hand_kpts

    def _posture_ok(self, feat):
        r = self._hands_raised(feat); v = self._hands_visible(feat)
        self.dbg_hands_raised = r; self.dbg_hands_visible = v
        return r and v

    def manual_toggle(self):
        if self.state == self.MANUAL:
            return self._finalize()
        self._feat_buf = list(self._recent_feat)
        self._frame_buf = list(self._recent_frame)
        self.state = self.MANUAL
        print("  [MANUAL] Recording... press [S] to stop")
        return None

    def update(self, feat, raw_frame=None):
        """Feed one frame + optional raw BGR frame. Returns (segment, frames) or (None, None)."""
        w = self._wrist_xy(feat)
        self._recent_feat.append(feat.copy())
        if raw_frame is not None:
            self._recent_frame.append(raw_frame.copy())
        if self._prev_wrist is not None:
            d = np.sqrt(((w - self._prev_wrist)**2).reshape(2, 2).sum(axis=1)).mean()
            self._disp_hist.append(float(d))
        self._prev_wrist = w.copy()
        motion = self._motion(); self.dbg_motion = motion

        if self.state == self.MANUAL:
            self._feat_buf.append(feat.copy())
            if raw_frame is not None: self._frame_buf.append(raw_frame.copy())
            if len(self._feat_buf) >= 300: return self._finalize()
            return None

        if self.state == self.COOLDOWN:
            self._cd_count -= 1
            if self._cd_count <= 0: self.state = self.IDLE
            return None

        if self.state == self.IDLE:
            if motion >= self.start_threshold and self._posture_ok(feat):
                self._feat_buf = list(self._recent_feat)
                self._frame_buf = list(self._recent_frame)
                self._low_count = 0; self.state = self.SIGNING
            return None

        if self.state == self.SIGNING:
            self._feat_buf.append(feat.copy())
            if raw_frame is not None: self._frame_buf.append(raw_frame.copy())
            if len(self._feat_buf) >= self.max_sign_frames:
                return self._finalize()
            if motion < self.stop_threshold or not self._posture_ok(feat):
                self._low_count += 1
                if self._low_count >= self.stop_patience: return self._finalize()
            else: self._low_count = 0
            return None
        return None

    def _finalize(self):
        seg = np.stack(self._feat_buf, axis=0) if self._feat_buf else None
        frames = list(self._frame_buf)
        self._feat_buf.clear(); self._frame_buf.clear()
        self._low_count = 0; self._cd_count = self.cooldown_frames
        self.state = self.COOLDOWN
        if seg is not None and seg.shape[0] >= self.min_sign_frames:
            return (seg, frames)
        return None

    @property
    def current_motion(self): return self._motion()
    @property
    def buffer_len(self): return len(self._feat_buf)


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA COLLECTOR — saves video clips + keypoints for retraining
# ═══════════════════════════════════════════════════════════════════════════════

class DataCollector:
    """
    Saves auto-trimmed sign clips for active learning.

    Directory structure:
        collect_dir/
            HELLO/
                20260214_183045_001.mp4
                20260214_183045_001.npy
            DRINK/
                ...
            metadata.jsonl   (one JSON object per line, append-mode)
    """
    def __init__(self, collect_dir: str, fps: float = 30.0):
        self.collect_dir = Path(collect_dir)
        self.collect_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self._counter = 0
        self.meta_path = self.collect_dir / "metadata.jsonl"
        # Count existing clips
        existing = list(self.collect_dir.rglob("*.npy"))
        self._counter = len(existing)
        print(f"[COLLECTOR] Dir: {self.collect_dir} | Existing clips: {self._counter}")

    def save(self, label: str, keypoints: np.ndarray,
             frames: List[np.ndarray], prediction: str,
             confidence: float, was_corrected: bool) -> Path:
        """Save a labeled clip. Returns the .npy path."""
        safe_label = self._sanitize(label.upper())
        label_dir = self.collect_dir / safe_label
        label_dir.mkdir(parents=True, exist_ok=True)

        self._counter += 1
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"{ts}_{self._counter:04d}"

        # Save keypoints .npy (T, 133, 7) — directly usable for training
        npy_path = label_dir / f"{stem}.npy"
        np.save(str(npy_path), keypoints.astype(np.float32))

        # Save video .mp4
        mp4_path = label_dir / f"{stem}.mp4"
        if frames and len(frames) > 0:
            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(mp4_path), fourcc, self.fps, (w, h))
            for f in frames:
                writer.write(f)
            writer.release()

        # Append metadata
        meta = {
            "label": label.upper(),
            "npy_path": str(npy_path),
            "mp4_path": str(mp4_path),
            "num_frames": int(keypoints.shape[0]),
            "num_video_frames": len(frames),
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "was_corrected": was_corrected,
            "timestamp": ts,
            "num_keypoints": int(keypoints.shape[1]) if keypoints.ndim == 3 else NUM_KPTS,
            "feature_dim": int(keypoints.shape[2]) if keypoints.ndim == 3 else FEAT_DIM,
        }
        with open(self.meta_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(meta) + "\n")

        print(f"  [SAVED] {safe_label}/{stem} | {keypoints.shape[0]}f | "
              f"{'corrected' if was_corrected else 'confirmed'}")
        return npy_path

    @staticmethod
    def _sanitize(name: str) -> str:
        return "".join(c if c.isalnum() or c in "-_" else "_" for c in name).strip("_")

    @property
    def total_saved(self) -> int:
        return self._counter


# ═══════════════════════════════════════════════════════════════════════════════
#  CAMERA
# ═══════════════════════════════════════════════════════════════════════════════

class CameraThread:
    def __init__(self, src=0, w=1280, h=720):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not self.cap.isOpened(): self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened(): raise RuntimeError(f"No camera {src}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock(); self._frame = None; self._run = True
        self._t = threading.Thread(target=self._read, daemon=True); self._t.start()
        self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[Camera] {self.W}x{self.H}")

    def _read(self):
        while self._run:
            ok, f = self.cap.read()
            if not ok: time.sleep(0.001); continue
            with self._lock: self._frame = f

    def read(self):
        with self._lock: return self._frame.copy() if self._frame is not None else None

    def release(self):
        self._run = False; self._t.join(timeout=2); self.cap.release()


# ═══════════════════════════════════════════════════════════════════════════════
#  HUD DRAWING
# ═══════════════════════════════════════════════════════════════════════════════

def overlay_rect(img, p1, p2, col, a=0.72):
    x1, y1 = max(0, p1[0]), max(0, p1[1])
    x2, y2 = min(img.shape[1], p2[0]), min(img.shape[0], p2[1])
    if x2 <= x1 or y2 <= y1: return
    sub = img[y1:y2, x1:x2]
    cv2.addWeighted(np.full_like(sub, col, np.uint8), a, sub, 1 - a, 0, sub)
    img[y1:y2, x1:x2] = sub


def draw_skel(img, feat, fw, fh, idx, dc, lc):
    pts = {}
    for li, gi in enumerate(idx):
        if gi < feat.shape[0] and feat[gi, 2] >= CONF_THRESH:
            pts[li] = (int(feat[gi, 0] * fw), int(feat[gi, 1] * fh))
    for a, b in HAND_BONES:
        if a in pts and b in pts: cv2.line(img, pts[a], pts[b], lc, 1, cv2.LINE_AA)
    for _, (px, py) in pts.items(): cv2.circle(img, (px, py), 3, dc, -1, cv2.LINE_AA)


def draw_hud(img, sp, motion, fps, conf_lbl, conf_c, raw_lbl, raw_c, raw5,
             ct, hist, nc, st_t, sp_t, dbg, seg_n, review_mode, type_buf,
             collector_count):
    H, W = img.shape[:2]
    pw = min(420, W // 3); px = W - pw - 10

    # ── Status panel (top-left) ──
    overlay_rect(img, (6, 6), (395, 130), C_PANEL)
    cv2.putText(img, f"FPS:{fps:.0f} | {nc} signs | #{seg_n} | saved:{collector_count}",
                (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.40, C_CYAN, 1, cv2.LINE_AA)

    sc = {"idle": C_GRAY, "signing": C_YELLOW, "cooldown": C_CYAN, "manual": C_MAG
          }.get(sp.state, C_GRAY)
    stxt = sp.state.upper()
    if sp.state in ("signing", "manual"): stxt += f" ({sp.buffer_len}f)"
    cv2.putText(img, f"State: {stxt}", (14, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, sc, 1, cv2.LINE_AA)

    # Motion bar
    mc = C_GREEN if motion > st_t else C_GRAY
    cv2.putText(img, f"Motion: {motion:.5f}", (14, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, mc, 1, cv2.LINE_AA)
    bx, by, bw, bh = 14, 76, 370, 8
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), C_BG, -1)
    fill = int(bw * min(motion / 0.025, 1.0))
    if fill > 0:
        cv2.rectangle(img, (bx + 1, by + 1), (bx + fill, by + bh - 1),
                      C_GREEN if motion >= st_t else C_GRAY, -1)
    cv2.line(img, (bx + int(bw * min(st_t / 0.025, 1)), by - 1),
             (bx + int(bw * min(st_t / 0.025, 1)), by + bh + 1), C_GREEN, 1)

    # Posture
    rc2 = C_GREEN if sp.dbg_hands_raised else C_RED
    vc = C_GREEN if sp.dbg_hands_visible else C_RED
    cv2.putText(img, f"Raised:{'Y' if sp.dbg_hands_raised else 'N'}",
                (14, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.32, rc2, 1, cv2.LINE_AA)
    cv2.putText(img, f"Visible:{'Y' if sp.dbg_hands_visible else 'N'}",
                (150, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.32, vc, 1, cv2.LINE_AA)

    if sp.state == "manual":
        cv2.putText(img, "Press [S] to stop & classify", (14, 118),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, C_MAG, 1, cv2.LINE_AA)
    elif sp.state == "idle" and not review_mode:
        cv2.putText(img, "[S] manual sign | auto = raise hands + move",
                    (14, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.30, C_GRAY, 1, cv2.LINE_AA)

    # ── Right panel ──
    ph = 250 if review_mode else 220
    overlay_rect(img, (px, 6), (W - 6, 6 + ph), C_PANEL)
    yo = 28

    if review_mode:
        # REVIEW MODE — show prediction + correction options
        cv2.putText(img, "REVIEW — Is this correct?", (px + 12, yo),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, C_YELLOW, 1, cv2.LINE_AA)
        yo += 24
        cv2.putText(img, raw_lbl if raw_lbl else "???", (px + 12, yo),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, C_ACCENT, 1, cv2.LINE_AA)
        yo += 10
        # Conf bar
        bw2 = pw - 80
        cv2.rectangle(img, (px + 12, yo), (px + 12 + bw2, yo + 12), C_BG, -1)
        cf = int(bw2 * min(raw_c, 1.0))
        if cf > 0:
            cv2.rectangle(img, (px + 13, yo + 1), (px + 12 + cf, yo + 11),
                          C_GREEN if raw_c >= ct else C_RED, -1)
        cv2.putText(img, f"{raw_c * 100:.0f}%", (px + 12 + bw2 + 6, yo + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, C_WHITE, 1, cv2.LINE_AA)
        yo += 22

        # Top-5 with number keys
        if raw5:
            for rk, (l, p) in enumerate(raw5[:5], 1):
                cv2.putText(img, f"[{rk}] {l} ({p * 100:.1f}%)", (px + 12, yo),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                            C_GREEN if rk == 1 else C_WHITE, 1, cv2.LINE_AA)
                yo += 16
        yo += 4

        cv2.putText(img, "[Y] correct  [1-5] pick  [X] skip", (px + 12, yo),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, C_YELLOW, 1, cv2.LINE_AA)
        yo += 16
        cv2.putText(img, "[T] type label manually", (px + 12, yo),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, C_CYAN, 1, cv2.LINE_AA)

        if type_buf is not None:
            yo += 20
            cv2.putText(img, f"Type: {type_buf}_", (px + 12, yo),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, C_MAG, 1, cv2.LINE_AA)
            yo += 16
            cv2.putText(img, "[ENTER] confirm  [ESC] cancel", (px + 12, yo),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, C_GRAY, 1, cv2.LINE_AA)

    elif raw_lbl is not None:
        ok = raw_c >= ct
        cv2.putText(img, "ACCEPTED" if ok else "REJECTED", (px + 12, yo),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, C_GREEN if ok else C_RED, 1, cv2.LINE_AA)
        yo += 22
        cv2.putText(img, raw_lbl, (px + 12, yo),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_GREEN if ok else C_ORANGE, 1, cv2.LINE_AA)
        yo += 8
        bw2 = pw - 80
        cv2.rectangle(img, (px + 12, yo), (px + 12 + bw2, yo + 14), C_BG, -1)
        cf = int(bw2 * min(raw_c, 1.0))
        if cf > 0:
            cv2.rectangle(img, (px + 13, yo + 1), (px + 12 + cf, yo + 13),
                          C_GREEN if raw_c >= ct else C_RED, -1)
        cv2.putText(img, f"{raw_c * 100:.0f}%", (px + 12 + bw2 + 6, yo + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_WHITE, 1, cv2.LINE_AA)
        yo += 28
        if raw5:
            for rk, (l, p) in enumerate(raw5[:5], 1):
                cv2.putText(img, f"{rk}. {l} ({p * 100:.1f}%)", (px + 12, yo),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                            C_WHITE if rk == 1 else C_GRAY, 1, cv2.LINE_AA)
                yo += 14
    else:
        cv2.putText(img, "Press [S] to sign", (px + 12, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_GRAY, 1, cv2.LINE_AA)

    cv2.putText(img, f"Thresh: {ct * 100:.0f}% [+/-]", (px + 12, 6 + ph - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, C_GRAY, 1, cv2.LINE_AA)

    # ── Confirmed sign ──
    cy = 6 + ph + 10
    overlay_rect(img, (px, cy), (W - 6, cy + 60), C_SIGN_BG)
    if conf_lbl:
        cv2.putText(img, conf_lbl.upper(), (px + 14, cy + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, C_ACCENT, 2, cv2.LINE_AA)
    else:
        cv2.putText(img, "-- waiting --", (px + 14, cy + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, C_GRAY, 1, cv2.LINE_AA)

    # ── Translation ribbon ──
    if hist:
        rh = 48
        overlay_rect(img, (6, H - rh - 6), (W - 6, H - 6), C_PANEL)
        cv2.putText(img, "Translation:", (14, H - rh + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, C_GRAY, 1, cv2.LINE_AA)
        cv2.putText(img, "  >  ".join(hist[-8:]), (14, H - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_WHITE, 1, cv2.LINE_AA)

    keys_txt = "[S]ign [Q]uit [R]eset [C]lear [D]ebug [+/-]thresh"
    cv2.putText(img, keys_txt, (8, H - 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, C_GRAY, 1, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════════
#  CHECKPOINT LOADER
# ═══════════════════════════════════════════════════════════════════════════════

def load_ckpt(path, dev, ema=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]; l2i = ck["label2idx"]
    m = SignTransformer(
        FLAT_DIM, len(l2i), int(cfg["d_model"]), int(cfg["n_heads"]),
        int(cfg["num_layers"]), int(cfg["dim_feedforward"]),
        float(cfg["dropout"]), float(cfg["input_dropout"]),
        int(cfg["max_frames"]), cfg.get("pooling", "cls")
    ).to(dev).eval()
    st = ck["ema_state"] if (ema and "ema_state" in ck) else ck["model_state"]
    m.load_state_dict(st, strict=True)
    print(f"[INFO] {len(l2i)} classes | d={cfg['d_model']} | best={ck.get('best_val_acc', '?')}")
    return m, l2i, cfg


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="ASL Translation v6 — Active Learning")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu", "mps"])
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--conf_threshold", type=float, default=0.25)
    p.add_argument("--start_threshold", type=float, default=0.008)
    p.add_argument("--stop_threshold", type=float, default=0.003)
    p.add_argument("--max_sign_frames", type=int, default=70)
    p.add_argument("--collect_dir", default=DEFAULT_COLLECT_DIR,
                   help="Dir to save collected sign clips for retraining.")
    p.add_argument("--auto_save", type=int, default=1,
                   help="1=enter review mode after each prediction. 0=no review.")
    p.add_argument("--debug", type=int, default=0)
    p.add_argument("--show_skeleton", type=int, default=1)
    p.add_argument("--rtmw_mode", default="performance")
    p.add_argument("--rtmw_backend", default="onnxruntime")
    p.add_argument("--rtmw_device", default="cuda")
    args = p.parse_args()

    if not os.path.isfile(args.checkpoint):
        print(f"[ERROR] Not found: {args.checkpoint}"); return
    if args.device == "cuda" and not torch.cuda.is_available(): args.device = "cpu"
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model, l2i, cfg = load_ckpt(args.checkpoint, dev)
    i2l = {v: k for k, v in l2i.items()}
    mf = int(cfg.get("max_frames", 128)); nc = len(l2i)
    vnc = int(cfg.get("val_num_clips", 3)); vmc = int(cfg.get("val_max_frames_cap", 384))

    # GPU warmup
    if dev.type == "cuda":
        # Flat dim is now 218 + 92 + 184 = 494 based on the processors (it might be different, let's just make it dynamically determined later or approximate)
        d = torch.randn(1, mf, 494, device=dev)
        m = torch.ones(1, mf, dtype=torch.bool, device=dev)
        try:
            with torch.no_grad(), torch.amp.autocast("cuda"):
                for _ in range(3): model(d, m)
        except Exception:
            pass # Dimension mismatch is expected if loading old model, this is just warmup

    mp_holistic = mp.solutions.holistic
    wb = mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        refine_face_landmarks=True
    )
    
    tk = PersonTracker(); fe = FrameFeatureExtractor()
    sp = SignSpotter(start_threshold=args.start_threshold,
                     stop_threshold=args.stop_threshold,
                     max_sign_frames=args.max_sign_frames)
    cam = CameraThread(args.camera)
    collector = DataCollector(args.collect_dir)

    # State
    hist, paused, dbg = [], False, bool(args.debug)
    fpsd = deque(maxlen=30)
    cl, cc = None, 0.0           # confirmed label/conf
    rl, rc, r5 = None, 0.0, []   # raw prediction
    cf, cm2 = None, 0.0          # current feat/motion
    ct = args.conf_threshold; sn = 0

    # Review mode state
    review_mode = False
    review_segment = None         # (T, 133, 7) keypoints
    review_frames = None          # list of BGR frames
    review_prediction = None
    review_confidence = 0.0
    type_buf = None               # None = not typing, str = typing mode

    print("\n" + "=" * 70)
    print("  ASL TRANSLATION v6 — ACTIVE LEARNING")
    print(f"  {nc} signs | thresh {ct * 100:.0f}%")
    print(f"  Collecting data to: {args.collect_dir}")
    print(f"  [S] manual sign | [Y] confirm | [1-5] pick | [T] type | [X] skip")
    print("=" * 70 + "\n")

    def do_classify(result):
        nonlocal rl, rc, r5, cl, cc, sn, hist
        nonlocal review_mode, review_segment, review_frames
        nonlocal review_prediction, review_confidence

        seg, frames = result
        sn += 1; sf = seg.shape[0]
        if dbg: print(f"\n  [SEG #{sn}] {sf}f")

        probs = classify_segment(model, seg, mf, dev, nc, vmc, vnc, dbg)
        tc, ti = probs.max(0)
        rc = float(tc.item()); rl = i2l.get(int(ti.item()), "???")
        k = min(5, nc); tv, tii = probs.topk(k)
        r5 = [(i2l.get(int(i.item()), "?"), float(v.item())) for v, i in zip(tv, tii)]

        if dbg:
            for rk, (l, prob) in enumerate(r5, 1):
                print(f"    {rk}. {l:20s} {prob * 100:5.1f}%")

        if rc >= ct:
            cl = rl; cc = rc
            if not hist or hist[-1] != cl: hist.append(cl)
            print(f"  >>> ACCEPTED: {cl} ({cc * 100:.1f}%) | {sf}f")
        else:
            print(f"  [REJECTED] {rl} ({rc * 100:.1f}%) < {ct * 100:.0f}% | {sf}f")

        # Enter review mode for data collection
        if args.auto_save:
            review_mode = True
            review_segment = seg
            review_frames = frames
            review_prediction = rl
            review_confidence = rc
            type_buf = None

    def save_with_label(label: str, corrected: bool):
        nonlocal review_mode, review_segment, review_frames, type_buf
        if review_segment is not None:
            collector.save(label, review_segment, review_frames or [],
                           review_prediction or "???", review_confidence, corrected)
        review_mode = False; review_segment = None
        review_frames = None; type_buf = None

    def exit_review():
        nonlocal review_mode, review_segment, review_frames, type_buf
        review_mode = False; review_segment = None
        review_frames = None; type_buf = None

    win = "ASL Translation"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    try:
        while True:
            t0 = time.perf_counter()
            fr = cam.read()
            if fr is None: time.sleep(0.003); continue
            disp = fr.copy(); H, W = fr.shape[:2]

            if not paused and not review_mode:
                f_rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                mp_results = wb.process(f_rgb)
                feat = fe.process(mp_results, W, H)
                cf = feat; cm2 = sp.current_motion
                result = sp.update(feat, fr)  # pass raw frame for video saving
                if result is not None:
                    do_classify(result)

            # Skeleton
            if args.show_skeleton and cf is not None:
                draw_skel(disp, cf, W, H, HAND_L, (200, 255, 100), (150, 200, 80))
                draw_skel(disp, cf, W, H, HAND_R, (100, 200, 255), (80, 160, 200))
                for idx, col in [(WRIST_L, (50, 255, 50)), (WRIST_R, (255, 100, 50))]:
                    if cf[idx, 2] >= CONF_THRESH:
                        cv2.circle(disp, (int(cf[idx, 0] * W), int(cf[idx, 1] * H)),
                                   6, col, 2, cv2.LINE_AA)

            # Border
            if sp.state == "signing":
                cv2.rectangle(disp, (0, 0), (W - 1, H - 1), (0, 200, 255), 3)
            elif sp.state == "manual":
                cv2.rectangle(disp, (0, 0), (W - 1, H - 1), (200, 50, 200), 4)
            elif review_mode:
                cv2.rectangle(disp, (0, 0), (W - 1, H - 1), (50, 200, 50), 3)

            fps = float(np.mean(fpsd)) if fpsd else 0.0
            draw_hud(disp, sp, cm2, fps, cl, cc, rl, rc, r5, ct, hist, nc,
                     args.start_threshold, args.stop_threshold, dbg, sn,
                     review_mode, type_buf, collector.total_saved)

            cv2.imshow(win, disp)
            fpsd.append(1.0 / max(time.perf_counter() - t0, 1e-6))

            key = cv2.waitKey(1) & 0xFF
            if key == 255: continue  # no key

            # ── TYPING MODE ──
            if type_buf is not None:
                if key == 13:  # ENTER
                    if type_buf and type_buf.strip():
                        typed_label = type_buf.strip().upper()
                        save_with_label(typed_label, corrected=True)
                        print(f"  [TYPED] Saved as: {typed_label}")
                    else:
                        type_buf = None
                elif key == 27:  # ESC cancel typing
                    type_buf = None
                elif key == 8:  # BACKSPACE
                    type_buf = type_buf[:-1]
                elif 32 <= key < 127:  # printable
                    type_buf += chr(key).upper()
                continue

            # ── REVIEW MODE ──
            if review_mode:
                if key in (ord("y"), ord("Y")):
                    save_with_label(review_prediction, corrected=False)
                elif key in (ord("x"), ord("X"), 27):
                    exit_review()
                    print("  [SKIP] Not saved.")
                elif key in (ord("t"), ord("T")):
                    type_buf = ""
                elif key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                    idx = key - ord("1")
                    if idx < len(r5):
                        lbl = r5[idx][0]
                        corrected = (idx != 0)
                        save_with_label(lbl, corrected=corrected)
                continue

            # ── NORMAL MODE ──
            if key in (ord("q"), ord("Q")): break
            elif key in (ord("s"), ord("S")):
                result = sp.manual_toggle()
                if result is not None: do_classify(result)
            elif key in (ord("r"), ord("R")):
                tk.reset(); fe.reset(); sp.reset(); hist.clear()
                cl = None; cc = 0.0; rl = None; rc = 0.0; r5 = []
                cf = None; cm2 = 0.0; sn = 0; exit_review()
            elif key in (ord("c"), ord("C")): hist.clear()
            elif key in (ord("d"), ord("D")): dbg = not dbg
            elif key == 32: paused = not paused
            elif key in (43, 61): ct = min(0.95, ct + 0.05)
            elif key in (45, 95): ct = max(0.05, ct - 0.05)

    except KeyboardInterrupt:
        pass
    finally:
        cam.release(); cv2.destroyAllWindows()
        print(f"\n[INFO] Total clips saved: {collector.total_saved}")
        print(f"[INFO] Data dir: {Path(args.collect_dir).resolve()}")
        print("[INFO] Done.")


if __name__ == "__main__":
    main()