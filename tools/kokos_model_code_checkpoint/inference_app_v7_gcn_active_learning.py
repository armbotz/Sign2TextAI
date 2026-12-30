#!/usr/bin/env python3
"""
inference_app_v7_gcn_active_learning.py — ASL Real-Time Translation v7
Active Learning + Data Collection + GCN / CTR-GCN checkpoint support.

This is a professional merge of the user's v6 active-learning collection app
with the newer webcam inference model stack.

What stays from v6:
  - Review mode after each prediction
  - Data collection (.mp4 + .npy + metadata.jsonl)
  - Manual [S] and auto-detect modes
  - Raw frame buffering for video clip saving
  - Local standalone OpenCV workflow

What is added from the newer webcam code:
  - Backward-compatible checkpoint loading for:
      * v7  Transformer only (no GCN)
      * v8  legacy spatial GCN
      * v9  CTR-GCN
  - Shared adjacency builders for 133-keypoint skeleton
  - GCN / CTR-GCN model definitions
  - Improved wrist-confidence-aware sign spotting
  - More responsive sign spotting defaults
  - Optional skeleton clearing when hands leave frame

Keys:
    S        — manual START/STOP recording
    Y        — confirm prediction is correct (during review)
    1-5      — select from top-5 predictions (during review)
    T        — type correct label manually (during review)
    X        — skip / don't save (during review)
    Q / ESC  — quit
    R        — reset
    SPACE    — pause
    +/-      — confidence threshold
    C        — clear accepted sign history
    D        — debug overlay

Usage:
    python inference_app_v7_gcn_active_learning.py --debug 1
    python inference_app_v7_gcn_active_learning.py --checkpoint "path/to/best_model.pt"
    python inference_app_v7_gcn_active_learning.py --collect_dir "data/collected"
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
import torch.nn.functional as F

from rtmlib import Wholebody


# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_CHECKPOINT = os.getenv(
    "CHECKPOINT_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "popsign_aslcitizen_run1", "best_model.pt"),
)
DEFAULT_COLLECT_DIR = r"data\collected"


# ═══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

NUM_KPTS = 133
FEAT_DIM = 7
FLAT_DIM = NUM_KPTS * FEAT_DIM
EMA_ALPHA = 0.25
CONF_THRESH = 0.2
WRIST_CONF_THRESH = 0.4
CENTER_WEIGHT = 0.35

HAND_L = list(range(91, 112))
HAND_R = list(range(112, 133))
WRIST_L, WRIST_R = 9, 10
SHOULDER_L, SHOULDER_R = 5, 6
HIP_L, HIP_R = 11, 12
LOWER_BODY = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

# Colors (BGR)
C_PANEL = (35, 35, 40)
C_GREEN = (80, 220, 100)
C_YELLOW = (50, 210, 245)
C_GRAY = (130, 130, 130)
C_WHITE = (235, 235, 235)
C_CYAN = (220, 195, 50)
C_ACCENT = (255, 160, 50)
C_BG = (25, 25, 25)
C_SIGN_BG = (50, 40, 30)
C_RED = (60, 60, 220)
C_ORANGE = (50, 150, 255)
C_MAG = (200, 50, 200)


# ═══════════════════════════════════════════════════════════════════════════════
#  SKELETON ADJACENCY — shared helpers for GCN and CTR-GCN
# ═══════════════════════════════════════════════════════════════════════════════

def _get_skeleton_edges_133() -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = []

    # Body skeleton (0-16)
    edges.extend([
        (0, 1), (0, 2), (1, 3), (2, 4),
        (0, 5), (0, 6), (5, 6),
        (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16),
    ])

    # Feet (17-22)
    edges.extend([
        (15, 17), (15, 18), (15, 19),
        (16, 20), (16, 21), (16, 22),
    ])

    # Face (23-90)
    for i in range(23, 38):
        edges.append((i, i + 1))
    for i in range(39, 43):
        edges.append((i, i + 1))
    for i in range(44, 48):
        edges.append((i, i + 1))
    for i in range(49, 53):
        edges.append((i, i + 1))
    for i in range(53, 57):
        edges.append((i, i + 1))
    for i in range(59, 64):
        edges.append((i, i + 1))
    edges.append((64, 59))
    for i in range(65, 70):
        edges.append((i, i + 1))
    edges.append((70, 65))
    for i in range(71, 82):
        edges.append((i, i + 1))
    edges.append((82, 71))
    for i in range(83, 90):
        edges.append((i, i + 1))
    edges.append((90, 83))
    edges.append((0, 49))

    # Left hand (91-111)
    lh = 91
    hand_bones_topo = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ]
    for a, b in hand_bones_topo:
        edges.append((lh + a, lh + b))
    edges.append((9, 91))

    # Right hand (112-132)
    rh = 112
    for a, b in hand_bones_topo:
        edges.append((rh + a, rh + b))
    edges.append((10, 112))

    return edges


def build_adjacency_133() -> np.ndarray:
    edges = _get_skeleton_edges_133()
    A = np.zeros((NUM_KPTS, NUM_KPTS), dtype=np.float32)
    for i, j in edges:
        if 0 <= i < NUM_KPTS and 0 <= j < NUM_KPTS:
            A[i, j] = 1.0
            A[j, i] = 1.0
    np.fill_diagonal(A, 1.0)

    D = A.sum(axis=1)
    D_inv_sqrt = np.zeros_like(D)  # Initialize with zeros
    non_zero_indices = D > 0  # Identify non-zero elements
    D_inv_sqrt[non_zero_indices] = 1.0 / np.sqrt(D[non_zero_indices])  # Compute only for non-zero elements
    D_mat = np.diag(D_inv_sqrt)
    return (D_mat @ A @ D_mat).astype(np.float32)


def build_adjacency_subsets_133(num_subsets: int = 3) -> np.ndarray:
    if num_subsets == 1:
        return build_adjacency_133()[np.newaxis, ...]

    edges = _get_skeleton_edges_133()
    adj_list = {i: set() for i in range(NUM_KPTS)}
    for i, j in edges:
        if 0 <= i < NUM_KPTS and 0 <= j < NUM_KPTS:
            adj_list[i].add(j)
            adj_list[j].add(i)

    root = 0
    depth = [-1] * NUM_KPTS
    depth[root] = 0
    queue = deque([root])
    while queue:
        node = queue.popleft()
        for neighbor in adj_list[node]:
            if depth[neighbor] == -1:
                depth[neighbor] = depth[node] + 1
                queue.append(neighbor)

    for i in range(NUM_KPTS):
        if depth[i] == -1:
            depth[i] = 0

    A_id = np.eye(NUM_KPTS, dtype=np.float32)
    A_centripetal = np.zeros((NUM_KPTS, NUM_KPTS), dtype=np.float32)
    A_centrifugal = np.zeros((NUM_KPTS, NUM_KPTS), dtype=np.float32)

    for i, j in edges:
        if not (0 <= i < NUM_KPTS and 0 <= j < NUM_KPTS):
            continue
        di, dj = depth[i], depth[j]
        if di > dj:
            A_centripetal[i, j] = 1.0
            A_centrifugal[j, i] = 1.0
        elif dj > di:
            A_centripetal[j, i] = 1.0
            A_centrifugal[i, j] = 1.0
        else:
            A_centripetal[i, j] = 1.0
            A_centripetal[j, i] = 1.0

    subsets = [A_id, A_centripetal, A_centrifugal]
    normed = []
    for A in subsets:
        D = A.sum(axis=1)
        D_inv_sqrt = np.zeros_like(D)  # Initialize with zeros
        non_zero_indices = D > 0  # Identify non-zero elements
        D_inv_sqrt[non_zero_indices] = 1.0 / np.sqrt(D[non_zero_indices])  # Compute only for non-zero elements
        D_mat = np.diag(D_inv_sqrt)
        normed.append((D_mat @ A @ D_mat).astype(np.float32))

    return np.stack(normed, axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL — supports v7 (no GCN), v8 (GCN), and v9 (CTR-GCN) checkpoints
# ═══════════════════════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        T = x.size(1)
        if T > self.pe.size(1):
            x = x[:, :self.pe.size(1)]
            T = self.pe.size(1)
        return x + self.pe[:, :T]


class GraphConvolution(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Linear(in_features, out_features, bias=True)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        support = torch.matmul(A, x)
        return self.weight(support)


class SpatialGCN(nn.Module):
    def __init__(
        self,
        in_channels: int = 7,
        hidden_channels: int = 64,
        out_channels: int = 7,
        num_layers: int = 2,
        num_joints: int = 133,
        dropout: float = 0.1,
    ):
        super().__init__()
        A_phys = build_adjacency_133()
        self.register_buffer("A_phys", torch.from_numpy(A_phys))
        self.A_learn = nn.Parameter(torch.randn(num_joints, num_joints) * 0.01)

        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()

        self.layers.append(GraphConvolution(in_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(num_joints))

        for _ in range(num_layers - 2):
            self.layers.append(GraphConvolution(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(num_joints))

        if num_layers >= 2:
            self.layers.append(GraphConvolution(hidden_channels, out_channels))
            self.bns.append(nn.BatchNorm1d(num_joints))

        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Linear(in_channels, out_channels)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        A = self.A_phys + torch.softmax(self.A_learn, dim=-1) * 0.1
        D = A.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        A_norm = A / D

        residual = self.residual(x)
        h = x
        for i, (gcn, bn) in enumerate(zip(self.layers, self.bns)):
            h = gcn(h, A_norm)
            h = bn(h)
            if i < len(self.layers) - 1:
                h = F.relu(h)
                h = self.dropout(h)
        return F.relu(h + residual)


class CTRGC(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, rel_reduction: int = 8):
        super().__init__()
        self.out_channels = out_channels
        self.rel_channels = max(1, in_channels // rel_reduction)

        self.fc_q = nn.Linear(in_channels, self.rel_channels, bias=False)
        self.fc_k = nn.Linear(in_channels, self.rel_channels, bias=False)
        self.fc_v = nn.Linear(in_channels, out_channels, bias=True)
        self.fc_rel = nn.Linear(self.rel_channels, out_channels, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1))

        nn.init.normal_(self.fc_q.weight, std=0.01)
        nn.init.normal_(self.fc_k.weight, std=0.01)
        nn.init.normal_(self.fc_rel.weight, std=0.01)

    def forward(
        self,
        x: torch.Tensor,
        A: torch.Tensor,
        B: int = None,
        T: int = None,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        N, K, C = x.shape

        if B is not None and T is not None and T > 1:
            x_bt = x.view(B, T, K, C)
            if mask is not None:
                m = mask.unsqueeze(-1).unsqueeze(-1).float()
                x_avg = (x_bt * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            else:
                x_avg = x_bt.mean(dim=1)
        else:
            x_avg = x
            B = N
            T = 1

        q = torch.tanh(self.fc_q(x_avg))
        k = torch.tanh(self.fc_k(x_avg))
        corr = torch.tanh(q.unsqueeze(2) - k.unsqueeze(1))
        Q = self.fc_rel(corr)
        A_refined = A.unsqueeze(0).unsqueeze(-1) + self.alpha * Q
        v = self.fc_v(x)

        if T > 1:
            v_bt = v.view(B, T, K, self.out_channels)
            out = torch.einsum("bijc,btjc->btic", A_refined, v_bt)
            return out.reshape(N, K, self.out_channels)

        return torch.einsum("bijc,bjc->bic", A_refined, v)


class CTRSpatialGCN(nn.Module):
    def __init__(
        self,
        in_channels: int = 7,
        channels: List[int] = None,
        rel_reduction: int = 8,
        num_subsets: int = 3,
        num_joints: int = 133,
        dropout: float = 0.1,
    ):
        super().__init__()

        if channels is None:
            channels = [7, 64, 64, 7]

        A_subsets = build_adjacency_subsets_133(num_subsets)
        self.register_buffer("A", torch.from_numpy(A_subsets))
        self.num_subsets = A_subsets.shape[0]
        self.num_layers = len(channels) - 1

        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.residuals = nn.ModuleList()

        for i in range(self.num_layers):
            c_in = channels[i]
            c_out = channels[i + 1]

            subset_ctrgcs = nn.ModuleList([
                CTRGC(c_in, c_out, rel_reduction)
                for _ in range(self.num_subsets)
            ])
            self.layers.append(subset_ctrgcs)
            self.bns.append(nn.BatchNorm1d(num_joints))

            if c_in != c_out:
                self.residuals.append(nn.Sequential(
                    nn.Linear(c_in, c_out, bias=False),
                    nn.BatchNorm1d(num_joints),
                ))
            else:
                self.residuals.append(nn.Identity())

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        B: int = None,
        T: int = None,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        for i, (ctrgc_list, bn, res) in enumerate(
            zip(self.layers, self.bns, self.residuals)
        ):
            residual = res(x)
            y = None
            for s, ctrgc in enumerate(ctrgc_list):
                ys = ctrgc(x, self.A[s], B=B, T=T, mask=mask)
                y = ys if y is None else y + ys

            y = bn(y)
            if i < self.num_layers - 1:
                y = F.relu(y + residual)
                y = self.dropout(y)
            else:
                y = F.relu(y + residual)
            x = y
        return x


class SignGCNTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes,
        d_model=256,
        n_heads=8,
        num_layers=4,
        dim_feedforward=768,
        dropout=0.30,
        input_dropout=0.20,
        max_len=128,
        pooling="cls",
        use_gcn=False,
        gcn_hidden=64,
        gcn_layers=2,
        gcn_dropout=0.1,
        use_ctr_gcn=False,
        ctr_gcn_channels=None,
        ctr_rel_reduction=8,
        ctr_num_subsets=3,
    ):
        super().__init__()
        self.pooling = pooling
        self.use_gcn = use_gcn
        self.use_ctr_gcn = use_ctr_gcn and use_gcn
        self.num_kpts = NUM_KPTS
        self.feat_dim = FEAT_DIM

        if use_gcn:
            if self.use_ctr_gcn:
                if ctr_gcn_channels is None:
                    ctr_gcn_channels = [FEAT_DIM, gcn_hidden, gcn_hidden, FEAT_DIM]
                self.gcn = CTRSpatialGCN(
                    in_channels=FEAT_DIM,
                    channels=ctr_gcn_channels,
                    rel_reduction=ctr_rel_reduction,
                    num_subsets=ctr_num_subsets,
                    num_joints=NUM_KPTS,
                    dropout=gcn_dropout,
                )
            else:
                self.gcn = SpatialGCN(
                    in_channels=FEAT_DIM,
                    hidden_channels=gcn_hidden,
                    out_channels=FEAT_DIM,
                    num_layers=gcn_layers,
                    num_joints=NUM_KPTS,
                    dropout=gcn_dropout,
                )

        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, d_model, kernel_size=5, padding=2),
            nn.BatchNorm1d(d_model), nn.ReLU(), nn.Dropout(input_dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model), nn.ReLU(), nn.Dropout(input_dropout),
        )
        self.pos = PositionalEncoding(d_model, max_len + 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model)) if pooling == "cls" else None

        enc = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)

        if self.cls is not None:
            nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x, mask):
        B, T, D = x.shape

        if self.use_gcn and D == self.num_kpts * self.feat_dim:
            x_3d = x.view(B, T, self.num_kpts, self.feat_dim)
            x_flat = x_3d.reshape(B * T, self.num_kpts, self.feat_dim)
            if self.use_ctr_gcn:
                x_gcn = self.gcn(x_flat, B=B, T=T, mask=mask)
            else:
                x_gcn = self.gcn(x_flat)
            x = x_gcn.reshape(B, T, D)

        x = self.stem(x.permute(0, 2, 1)).permute(0, 2, 1)

        if self.pooling == "cls":
            x = torch.cat([self.cls.expand(B, 1, -1), x], dim=1)
            mask = torch.cat(
                [torch.ones(B, 1, device=mask.device, dtype=torch.bool), mask],
                dim=1,
            )

        x = self.pos(x)
        h = self.encoder(x, src_key_padding_mask=~mask)

        if self.pooling == "cls":
            pooled = h[:, 0]
        else:
            m = mask.unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(1)
        return self.head(self.drop(pooled))


SignTransformer = SignGCNTransformer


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
        if keypoints is None:
            return None, None
        k = np.asarray(keypoints)
        if k.size == 0:
            return None, None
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
            self.prev_center = centers[best]
            self.have_prev = True
            return k[best].astype(np.float32), s[best].astype(np.float32)
        return None, None


# ═══════════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTOR
# ═══════════════════════════════════════════════════════════════════════════════

class FrameFeatureExtractor:
    def __init__(self):
        self.have_prev = False
        self.prev_xy = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        self.prev_v = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        self.prev_vis = np.zeros(NUM_KPTS, dtype=bool)
        self.sm_xy = np.zeros((NUM_KPTS, 2), dtype=np.float32)

    def reset(self):
        self.have_prev = False
        self.prev_xy[:] = 0
        self.prev_v[:] = 0
        self.prev_vis[:] = False
        self.sm_xy[:] = 0

    def process(self, p_kpts, p_scores, fw, fh):
        feat = np.zeros((NUM_KPTS, FEAT_DIM), dtype=np.float32)
        if p_kpts is not None:
            kp = np.asarray(p_kpts, dtype=np.float32)
            sc = np.asarray(p_scores, dtype=np.float32) if p_scores is not None else np.zeros(kp.shape[0], dtype=np.float32)
            xy = kp[:, 0:2].copy()
            if fw > 0 and fh > 0:
                xy[:, 0] /= float(fw)
                xy[:, 1] /= float(fh)
            K = min(NUM_KPTS, xy.shape[0])
            feat[:K, 0:2] = xy[:K]
            feat[:K, 2] = sc[:K]

        feat[LOWER_BODY, :] = 0.0
        xy = feat[:, 0:2]
        sc = feat[:, 2]
        vis = sc >= CONF_THRESH

        if EMA_ALPHA > 0:
            if not self.have_prev:
                self.sm_xy = xy.copy()
            else:
                self.sm_xy[vis] = (1.0 - EMA_ALPHA) * self.sm_xy[vis] + EMA_ALPHA * xy[vis]
            xy_use = self.sm_xy
        else:
            xy_use = xy

        v = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        a = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        if self.have_prev:
            ok = vis & self.prev_vis
            if ok.any():
                v[ok] = xy_use[ok] - self.prev_xy[ok]
                a[ok] = v[ok] - self.prev_v[ok]

        feat[:, 3:5] = v
        feat[:, 5:7] = a
        self.prev_xy = xy_use.copy()
        self.prev_v = v.copy()
        self.prev_vis = vis.copy()
        self.have_prev = True
        return feat


# ═══════════════════════════════════════════════════════════════════════════════
#  PREPROCESSING + CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_segment(seg, max_frames, cap=384):
    arr = seg.copy().astype(np.float32)
    T = arr.shape[0]
    mx = max(max_frames, cap)
    if T > mx:
        arr = arr[np.linspace(0, T - 1, mx).astype(np.int64)]
    arr[:, LOWER_BODY, :] = 0.0
    if arr.shape[1] == 133:
        c = (arr[:, SHOULDER_L, :2] + arr[:, SHOULDER_R, :2]) / 2.0
        arr[..., 0] -= c[:, 0:1]
        arr[..., 1] -= c[:, 1:2]
    x2 = arr.reshape(arr.shape[0], -1).astype(np.float32)
    mu = x2.mean(0, keepdims=True)
    sd = x2.std(0, keepdims=True) + 1e-6
    return (x2 - mu) / sd


def classify_segment(model, seg, mf, dev, nc, cap=384, clips=3, debug=False):
    T0 = seg.shape[0]
    x2 = preprocess_segment(seg, mf, cap)
    T, D = x2.shape
    if debug:
        print(f"    [DEBUG] {T0}->{T}f, dim={D}")

    if T <= mf:
        xt = torch.from_numpy(x2).unsqueeze(0).to(dev)
        mt = torch.ones(1, T, dtype=torch.bool, device=dev)
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            return torch.softmax(model(xt, mt), -1)[0]

    ms = T - mf
    starts = np.linspace(0, ms, clips).astype(int).tolist() if clips > 2 else ([ms // 2] if clips == 1 else [0, ms])
    cx, cm = [], []
    for s in starts:
        c = x2[s:s + mf]
        cl = c.shape[0]
        if cl < mf:
            c = np.concatenate([c, np.zeros((mf - cl, D), np.float32)])
            m = np.zeros(mf, bool)
            m[:cl] = True
        else:
            m = np.ones(mf, bool)
        cx.append(c)
        cm.append(m)

    xb = torch.from_numpy(np.stack(cx)).to(dev)
    mb = torch.from_numpy(np.stack(cm)).to(dev)
    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
        return torch.softmax(model(xb, mb), -1).mean(0)


# ═══════════════════════════════════════════════════════════════════════════════
#  SIGN SPOTTER — improved webcam logic + raw frame buffering for collection
# ═══════════════════════════════════════════════════════════════════════════════

class SignSpotter:
    IDLE = "idle"
    SIGNING = "signing"
    COOLDOWN = "cooldown"
    MANUAL = "manual"

    def __init__(
        self,
        start_threshold=0.005,
        stop_threshold=0.003,
        stop_patience=3,
        min_sign_frames=6,
        max_sign_frames=70,
        pre_frames=4,
        cooldown_frames=6,
        disp_window=5,
        min_hand_kpts=8,
    ):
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
        self._frame_buf: List[np.ndarray] = []
        self._low_count = 0
        self._cd_count = 0
        self._recent_feat: deque = deque(maxlen=pre_frames + 1)
        self._recent_frame: deque = deque(maxlen=pre_frames + 1)
        self._prev_wrist = None
        self._disp_hist: deque = deque(maxlen=disp_window)
        self.dbg_motion = 0.0
        self.dbg_hands_raised = False
        self.dbg_hands_visible = False

    def reset(self):
        self.state = self.IDLE
        self._feat_buf.clear()
        self._frame_buf.clear()
        self._low_count = 0
        self._cd_count = 0
        self._recent_feat.clear()
        self._recent_frame.clear()
        self._prev_wrist = None
        self._disp_hist.clear()

    def _wrist_xy(self, feat):
        return np.array(
            [feat[WRIST_L, 0], feat[WRIST_L, 1], feat[WRIST_R, 0], feat[WRIST_R, 1]],
            np.float32,
        )

    def _motion(self):
        return float(np.mean(list(self._disp_hist))) if len(self._disp_hist) >= 2 else 0.0

    def _hands_raised(self, feat):
        sh_y = (feat[SHOULDER_L, 1] + feat[SHOULDER_R, 1]) / 2.0
        hp_y = (feat[HIP_L, 1] + feat[HIP_R, 1]) / 2.0
        mid = (
            (sh_y + hp_y) / 2.0
            if (feat[HIP_L, 2] >= CONF_THRESH or feat[HIP_R, 2] >= CONF_THRESH)
            else sh_y + 0.15
        )
        return (feat[WRIST_L, 2] >= WRIST_CONF_THRESH and feat[WRIST_L, 1] < mid) or (
            feat[WRIST_R, 2] >= WRIST_CONF_THRESH and feat[WRIST_R, 1] < mid
        )

    def _hands_visible(self, feat):
        lv = sum(1 for i in HAND_L if feat[i, 2] >= CONF_THRESH)
        rv = sum(1 for i in HAND_R if feat[i, 2] >= CONF_THRESH)
        return max(lv, rv) >= self.min_hand_kpts

    def _posture_ok(self, feat):
        r = self._hands_raised(feat)
        v = self._hands_visible(feat)
        self.dbg_hands_raised = r
        self.dbg_hands_visible = v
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
        w = self._wrist_xy(feat)
        self._recent_feat.append(feat.copy())
        if raw_frame is not None:
            self._recent_frame.append(raw_frame.copy())

        if self._prev_wrist is not None:
            lw_conf = feat[WRIST_L, 2]
            rw_conf = feat[WRIST_R, 2]
            prev_lw_conf = self._recent_feat[-2][WRIST_L, 2] if len(self._recent_feat) >= 2 else 0.0
            prev_rw_conf = self._recent_feat[-2][WRIST_R, 2] if len(self._recent_feat) >= 2 else 0.0
            
            dists = []
            if lw_conf >= WRIST_CONF_THRESH and prev_lw_conf >= WRIST_CONF_THRESH:
                dists.append(np.linalg.norm(w[0:2] - self._prev_wrist[0:2]))
            if rw_conf >= WRIST_CONF_THRESH and prev_rw_conf >= WRIST_CONF_THRESH:
                dists.append(np.linalg.norm(w[2:4] - self._prev_wrist[2:4]))
                
            if dists:
                self._disp_hist.append(float(np.mean(dists)))
            else:
                self._disp_hist.append(0.0)
        self._prev_wrist = w.copy()

        motion = self._motion()
        self.dbg_motion = motion

        # Keep posture flags fresh for UI/debug even outside IDLE/SIGNING.
        self._posture_ok(feat)

        if self.state == self.MANUAL:
            self._feat_buf.append(feat.copy())
            if raw_frame is not None:
                self._frame_buf.append(raw_frame.copy())
            if len(self._feat_buf) >= 300:
                return self._finalize()
            return None

        if self.state == self.COOLDOWN:
            self._cd_count -= 1
            if self._cd_count <= 0:
                self.state = self.IDLE
            return None

        if self.state == self.IDLE:
            if motion >= self.start_threshold and self._posture_ok(feat):
                self._feat_buf = list(self._recent_feat)
                self._frame_buf = list(self._recent_frame)
                self._low_count = 0
                self.state = self.SIGNING
            return None

        if self.state == self.SIGNING:
            self._feat_buf.append(feat.copy())
            if raw_frame is not None:
                self._frame_buf.append(raw_frame.copy())
            if len(self._feat_buf) >= self.max_sign_frames:
                return self._finalize()
            if motion < self.stop_threshold or not self._posture_ok(feat):
                self._low_count += 1
                if self._low_count >= self.stop_patience:
                    return self._finalize()
            else:
                self._low_count = 0
            return None

        return None

    def _finalize(self):
        seg = np.stack(self._feat_buf, axis=0) if self._feat_buf else None
        frames = list(self._frame_buf)
        self._feat_buf.clear()
        self._frame_buf.clear()
        self._low_count = 0
        self._cd_count = self.cooldown_frames
        self.state = self.COOLDOWN
        if seg is not None and seg.shape[0] >= self.min_sign_frames:
            return seg, frames
        return None

    @property
    def current_motion(self):
        return self._motion()

    @property
    def buffer_len(self):
        return len(self._feat_buf)


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA COLLECTOR — saves video clips + keypoints for retraining
# ═══════════════════════════════════════════════════════════════════════════════

class DataCollector:
    def __init__(self, collect_dir: str, fps: float = 30.0):
        self.collect_dir = Path(collect_dir)
        self.collect_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self._counter = 0
        self.meta_path = self.collect_dir / "metadata.jsonl"
        existing = list(self.collect_dir.rglob("*.npy"))
        self._counter = len(existing)
        print(f"[COLLECTOR] Dir: {self.collect_dir} | Existing clips: {self._counter}")

    def save(
        self,
        label: str,
        keypoints: np.ndarray,
        frames: List[np.ndarray],
        prediction: str,
        confidence: float,
        was_corrected: bool,
    ) -> Path:
        safe_label = self._sanitize(label.upper())
        label_dir = self.collect_dir / safe_label
        label_dir.mkdir(parents=True, exist_ok=True)

        self._counter += 1
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"{ts}_{self._counter:04d}"

        npy_path = label_dir / f"{stem}.npy"
        np.save(str(npy_path), keypoints.astype(np.float32))

        mp4_path = label_dir / f"{stem}.mp4"
        if frames:
            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(mp4_path), fourcc, self.fps, (w, h))
            for f in frames:
                writer.write(f)
            writer.release()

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

        print(
            f"  [SAVED] {safe_label}/{stem} | {keypoints.shape[0]}f | "
            f"{'corrected' if was_corrected else 'confirmed'}"
        )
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
    def __init__(self, src=0, w=640, h=480):
        # Use DirectShow backend for better compatibility
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            print(f"[ERROR] Camera {src} failed to open with DSHOW backend.")
            raise RuntimeError(f"No camera {src}")
        print(f"[INFO] Camera {src} opened successfully with DSHOW backend.")

        # Set lower resolution for compatibility
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._frame = None
        self._run = True
        self._t = threading.Thread(target=self._read, daemon=True)
        self._t.start()
        self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[Camera] Resolution: {self.W}x{self.H}")

    def _read(self):
        while self._run:
            ok, f = self.cap.read()
            if not ok:
                print("[WARNING] Failed to grab frame. Retrying...")
                time.sleep(0.001)
                continue
            with self._lock:
                self._frame = cv2.flip(f, 1)

    def read(self):
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def release(self):
        self._run = False
        self._t.join(timeout=2)
        try:
            self.cap.release()
            print("[INFO] Camera released successfully.")
        except Exception as e:
            print(f"[ERROR] Failed to release camera: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
#  HUD DRAWING
# ═══════════════════════════════════════════════════════════════════════════════

def overlay_rect(img, p1, p2, col, a=0.72):
    x1, y1 = max(0, p1[0]), max(0, p1[1])
    x2, y2 = min(img.shape[1], p2[0]), min(img.shape[0], p2[1])
    if x2 <= x1 or y2 <= y1:
        return
    sub = img[y1:y2, x1:x2]
    cv2.addWeighted(np.full_like(sub, col, np.uint8), a, sub, 1 - a, 0, sub)
    img[y1:y2, x1:x2] = sub


def draw_skel(img, feat, fw, fh, idx, dc, lc):
    pts = {}
    for li, gi in enumerate(idx):
        if gi < feat.shape[0] and feat[gi, 2] >= CONF_THRESH:
            pts[li] = (int(feat[gi, 0] * fw), int(feat[gi, 1] * fh))
    for a, b in HAND_BONES:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], lc, 1)
    for _, (px, py) in pts.items():
        cv2.circle(img, (px, py), 3, dc, -1)


def draw_hud(
    img,
    sp,
    motion,
    fps,
    conf_lbl,
    conf_c,
    raw_lbl,
    raw_c,
    raw5,
    ct,
    hist,
    nc,
    st_t,
    dbg,
    seg_n,
    review_mode,
    type_buf,
    collector_count,
):
    H, W = img.shape[:2]
    pw = min(420, W // 3)
    px = W - pw - 10

    overlay_rect(img, (6, 6), (395, 130), C_PANEL)
    cv2.putText(
        img,
        f"FPS:{fps:.0f} | {nc} signs | #{seg_n} | saved:{collector_count}",
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        C_CYAN,
        1,
        1,
    )

    sc = {
        "idle": C_GRAY,
        "signing": C_YELLOW,
        "cooldown": C_CYAN,
        "manual": C_MAG,
    }.get(sp.state, C_GRAY)
    stxt = sp.state.upper()
    if sp.state in ("signing", "manual"):
        stxt += f" ({sp.buffer_len}f)"
    cv2.putText(img, f"State: {stxt}", (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, sc, 1)

    mc = C_GREEN if motion > st_t else C_GRAY
    cv2.putText(img, f"Motion: {motion:.5f}", (14, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.34, mc, 1)
    bx, by, bw, bh = 14, 76, 370, 8
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), C_BG, -1)
    fill = int(bw * min(motion / 0.025, 1.0))
    if fill > 0:
        cv2.rectangle(img, (bx + 1, by + 1), (bx + fill, by + bh - 1), C_GREEN if motion >= st_t else C_GRAY, -1)
    cv2.line(img, (bx + int(bw * min(st_t / 0.025, 1)), by - 1), (bx + int(bw * min(st_t / 0.025, 1)), by + bh + 1), C_GREEN, 1)

    rc2 = C_GREEN if sp.dbg_hands_raised else C_RED
    vc = C_GREEN if sp.dbg_hands_visible else C_RED
    cv2.putText(img, f"Raised:{'Y' if sp.dbg_hands_raised else 'N'}", (14, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.32, rc2, 1)
    cv2.putText(img, f"Visible:{'Y' if sp.dbg_hands_visible else 'N'}", (150, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.32, vc, 1)

    if sp.state == "manual":
        cv2.putText(img, "Press [S] to stop & classify", (14, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.34, C_MAG, 1)
    elif sp.state == "idle" and not review_mode:
        cv2.putText(img, "[S] manual sign | auto = raise hands + move", (14, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.30, C_GRAY, 1)

    ph = 250 if review_mode else 220
    overlay_rect(img, (px, 6), (W - 6, 6 + ph), C_PANEL)
    yo = 28

    if review_mode:
        cv2.putText(img, "REVIEW — Is this correct?", (px + 12, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.40, C_YELLOW, 1)
        yo += 24
        cv2.putText(img, raw_lbl if raw_lbl else "???", (px + 12, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.65, C_ACCENT, 1)
        yo += 10
        bw2 = pw - 80
        cv2.rectangle(img, (px + 12, yo), (px + 12 + bw2, yo + 12), C_BG, -1)
        cf = int(bw2 * min(raw_c, 1.0))
        if cf > 0:
            cv2.rectangle(img, (px + 13, yo + 1), (px + 12 + cf, yo + 11), C_GREEN if raw_c >= ct else C_RED, -1)
        cv2.putText(img, f"{raw_c * 100:.0f}%", (px + 12 + bw2 + 6, yo + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.34, C_WHITE, 1)
        yo += 22

        if raw5:
            for rk, (l, p) in enumerate(raw5[:5], 1):
                cv2.putText(img, f"[{rk}] {l} ({p * 100:.1f}%)", (px + 12, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.34, C_GREEN if rk == 1 else C_WHITE, 1)
                yo += 16
        yo += 4

        cv2.putText(img, "[Y] correct  [1-5] pick  [X] skip", (px + 12, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.32, C_YELLOW, 1)
        yo += 16
        cv2.putText(img, "[T] type label manually", (px + 12, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.32, C_CYAN, 1)

        if type_buf is not None:
            yo += 20
            cv2.putText(img, f"Type: {type_buf}_", (px + 12, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.50, C_MAG, 1)
            yo += 16
            cv2.putText(img, "[ENTER] confirm  [ESC] cancel", (px + 12, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.28, C_GRAY, 1)

    elif raw_lbl is not None:
        ok = raw_c >= ct
        cv2.putText(img, "ACCEPTED" if ok else "REJECTED", (px + 12, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.36, C_GREEN if ok else C_RED, 1)
        yo += 22
        cv2.putText(img, raw_lbl, (px + 12, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_GREEN if ok else C_ORANGE, 1)
        yo += 8
        bw2 = pw - 80
        cv2.rectangle(img, (px + 12, yo), (px + 12 + bw2, yo + 14), C_BG, -1)
        cf = int(bw2 * min(raw_c, 1.0))
        if cf > 0:
            cv2.rectangle(img, (px + 13, yo + 1), (px + 12 + cf, yo + 13), C_GREEN if raw_c >= ct else C_RED, -1)
        cv2.putText(img, f"{raw_c * 100:.0f}%", (px + 12 + bw2 + 6, yo + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_WHITE, 1)
        yo += 28
        if raw5:
            for rk, (l, p) in enumerate(raw5[:5], 1):
                cv2.putText(img, f"{rk}. {l} ({p * 100:.1f}%)", (px + 12, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.30, C_WHITE if rk == 1 else C_GRAY, 1)
                yo += 14
    else:
        cv2.putText(img, "Press [S] to sign", (px + 12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_GRAY, 1)

    cv2.putText(img, f"Thresh: {ct * 100:.0f}% [+/-]", (px + 12, 6 + ph - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.32, C_GRAY, 1)

    cy = 6 + ph + 10
    overlay_rect(img, (px, cy), (W - 6, cy + 60), C_SIGN_BG)
    if conf_lbl:
        cv2.putText(img, conf_lbl.upper(), (px + 14, cy + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, C_ACCENT, 2)
    else:
        cv2.putText(img, "-- waiting --", (px + 14, cy + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, C_GRAY, 1)

    if hist:
        rh = 48
        overlay_rect(img, (6, H - rh - 6), (W - 6, H - 6), C_PANEL)
        cv2.putText(img, "Accepted signs:", (14, H - rh + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, C_GRAY, 1)
        cv2.putText(img, "  >  ".join(hist[-8:]), (14, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_WHITE, 1)

    keys_txt = "[S]ign [Q]uit [R]eset [C]lear [D]ebug [+/-]thresh"
    cv2.putText(img, keys_txt, (8, H - 58), cv2.FONT_HERSHEY_SIMPLEX, 0.30, C_GRAY, 1)


# ═══════════════════════════════════════════════════════════════════════════════
#  CHECKPOINT LOADER — supports v7, v8, and v9 checkpoints
# ═══════════════════════════════════════════════════════════════════════════════

def _parse_ctr_channels(value):
    if isinstance(value, str):
        return [int(x.strip()) for x in value.split(",") if x.strip()]
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    return [7, 64, 64, 7]


def load_ckpt(path, dev, ema=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    l2i = ck["label2idx"]

    use_gcn = bool(cfg.get("use_gcn", False))
    gcn_hidden = int(cfg.get("gcn_hidden", 64))
    gcn_layers = int(cfg.get("gcn_layers", 2))
    gcn_dropout = float(cfg.get("gcn_dropout", 0.1))

    use_ctr_gcn = bool(cfg.get("use_ctr_gcn", False))
    ctr_gcn_channels = _parse_ctr_channels(cfg.get("ctr_gcn_channels", [7, 64, 64, 7]))
    ctr_rel_reduction = int(cfg.get("ctr_rel_reduction", 8))
    ctr_num_subsets = int(cfg.get("ctr_num_subsets", 3))

    m = SignGCNTransformer(
        FLAT_DIM,
        len(l2i),
        int(cfg["d_model"]),
        int(cfg["n_heads"]),
        int(cfg["num_layers"]),
        int(cfg["dim_feedforward"]),
        float(cfg["dropout"]),
        float(cfg["input_dropout"]),
        int(cfg["max_frames"]),
        cfg.get("pooling", "cls"),
        use_gcn=use_gcn,
        gcn_hidden=gcn_hidden,
        gcn_layers=gcn_layers,
        gcn_dropout=gcn_dropout,
        use_ctr_gcn=use_ctr_gcn,
        ctr_gcn_channels=ctr_gcn_channels,
        ctr_rel_reduction=ctr_rel_reduction,
        ctr_num_subsets=ctr_num_subsets,
    ).to(dev).eval()

    st = ck["ema_state"] if (ema and "ema_state" in ck) else ck["model_state"]
    m.load_state_dict(st, strict=True)

    gcn_str = ""
    if use_ctr_gcn:
        gcn_str = f" | CTR-GCN={ctr_gcn_channels} subsets={ctr_num_subsets}"
    elif use_gcn:
        gcn_str = f" | GCN=legacy h={gcn_hidden} layers={gcn_layers}"

    print(
        f"[INFO] {len(l2i)} classes | d={cfg['d_model']}{gcn_str} | best={ck.get('best_val_acc', '?')}"
    )
    return m, l2i, cfg


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="ASL Translation v7 — Active Learning + GCN")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu", "mps"])
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--conf_threshold", type=float, default=0.25)
    p.add_argument("--start_threshold", type=float, default=0.005)
    p.add_argument("--stop_threshold", type=float, default=0.003)
    p.add_argument("--max_sign_frames", type=int, default=70)
    p.add_argument("--collect_dir", default=DEFAULT_COLLECT_DIR, help="Dir to save collected sign clips for retraining.")
    p.add_argument("--auto_save", type=int, default=1, help="1=enter review mode after each prediction. 0=no review.")
    p.add_argument("--debug", type=int, default=0)
    p.add_argument("--show_skeleton", type=int, default=1)
    p.add_argument("--rtmw_mode", default="performance")
    p.add_argument("--rtmw_backend", default="onnxruntime")
    p.add_argument("--rtmw_device", default="cuda")
    args = p.parse_args()

    if not os.path.isfile(args.checkpoint):
        print(f"[ERROR] Not found: {args.checkpoint}")
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    if args.rtmw_device == "cuda" and not torch.cuda.is_available():
        args.rtmw_device = "cpu"

    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model, l2i, cfg = load_ckpt(args.checkpoint, dev)
    i2l = {v: k for k, v in l2i.items()}
    mf = int(cfg.get("max_frames", 128))
    nc = len(l2i)
    vnc = int(cfg.get("val_num_clips", 3))
    vmc = int(cfg.get("val_max_frames_cap", 384))

    if dev.type == "cuda":
        d = torch.randn(1, mf, FLAT_DIM, device=dev)
        m = torch.ones(1, mf, dtype=torch.bool, device=dev)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for _ in range(3):
                model(d, m)

    wb = Wholebody(mode=args.rtmw_mode, backend=args.rtmw_backend, device=args.rtmw_device)
    tk = PersonTracker()
    fe = FrameFeatureExtractor()
    sp = SignSpotter(
        start_threshold=args.start_threshold,
        stop_threshold=args.stop_threshold,
        max_sign_frames=args.max_sign_frames,
    )
    cam = CameraThread(args.camera)
    collector = DataCollector(args.collect_dir)

    hist, paused, dbg = [], False, bool(args.debug)
    fpsd = deque(maxlen=30)
    cl, cc = None, 0.0
    rl, rc, r5 = None, 0.0, []
    cf, cm2 = None, 0.0
    ct = args.conf_threshold
    sn = 0

    review_mode = False
    review_segment = None
    review_frames = None
    review_prediction = None
    review_confidence = 0.0
    type_buf = None

    print("\n" + "=" * 76)
    print("  ASL TRANSLATION v7 — ACTIVE LEARNING + GCN / CTR-GCN SUPPORT")
    print(f"  {nc} signs | thresh {ct * 100:.0f}%")
    print(f"  Collecting data to: {args.collect_dir}")
    print("  [S] manual sign | [Y] confirm | [1-5] pick | [T] type | [X] skip")
    print("=" * 76 + "\n")

    def do_classify(result):
        nonlocal sn, review_mode, type_buf
        seg, frames = result
        sn += 1
        sf = seg.shape[0]
        if dbg:
            print(f"\n  [SEG #{sn}] {sf}f")

        def _bg_classify():
            nonlocal rl, rc, r5, cl, cc, hist
            nonlocal review_segment, review_frames
            nonlocal review_prediction, review_confidence, review_mode, type_buf

            probs = classify_segment(model, seg, mf, dev, nc, vmc, vnc, dbg)
            tc, ti = probs.max(0)
            rc_val = float(tc.item())
            rl_val = i2l.get(int(ti.item()), "???")
            k = min(5, nc)
            tv, tii = probs.topk(k)
            r5_val = [(i2l.get(int(i.item()), "?"), float(v.item())) for v, i in zip(tv, tii)]

            if dbg:
                for rk, (l, prob) in enumerate(r5_val, 1):
                    print(f"    {rk}. {l:20s} {prob * 100:5.1f}%")

            # Safely update state for main thread viewing
            rl = rl_val
            rc = rc_val
            r5 = r5_val

            if rc >= ct:
                cl = rl
                cc = rc
                if not hist or hist[-1] != cl:
                    hist.append(cl)
                print(f"  >>> ACCEPTED: {cl} ({cc * 100:.1f}%) | {sf}f")
            else:
                print(f"  [REJECTED] {rl} ({rc * 100:.1f}%) < {ct * 100:.0f}% | {sf}f")

            if args.auto_save:
                review_segment = seg
                review_frames = frames
                review_prediction = rl
                review_confidence = rc
                type_buf = None
                review_mode = True

        # Offload the heavy model prediction to avoid dropping camera frames
        threading.Thread(target=_bg_classify, daemon=True).start()

    def save_with_label(label: str, corrected: bool):
        nonlocal review_mode, review_segment, review_frames, type_buf
        if review_segment is not None:
            collector.save(
                label,
                review_segment,
                review_frames or [],
                review_prediction or "???",
                review_confidence,
                corrected,
            )
        review_mode = False
        review_segment = None
        review_frames = None
        type_buf = None

    def exit_review():
        nonlocal review_mode, review_segment, review_frames, type_buf
        review_mode = False
        review_segment = None
        review_frames = None
        type_buf = None

    win = "ASL Translation"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    try:
        while True:
            t0 = time.perf_counter()
            fr = cam.read()
            if fr is None:
                time.sleep(0.003)
                continue
            disp = fr.copy()
            H, W = fr.shape[:2]

            if not paused and not review_mode:
                kp, sc = wb(fr)
                pk, ps = tk.select(kp, sc)
                feat = fe.process(pk, ps, W, H)
                cm2 = sp.current_motion
                result = sp.update(feat, fr)

                # Clear skeleton when hands are not visible.
                if pk is not None and sp._hands_visible(feat):
                    cf = feat
                else:
                    cf = None

                if result is not None:
                    do_classify(result)

            if args.show_skeleton and cf is not None:
                draw_skel(disp, cf, W, H, HAND_L, (200, 255, 100), (150, 200, 80))
                draw_skel(disp, cf, W, H, HAND_R, (100, 200, 255), (80, 160, 200))
                for idx, col in [(WRIST_L, (50, 255, 50)), (WRIST_R, (255, 100, 50))]:
                    if cf[idx, 2] >= CONF_THRESH:
                        cv2.circle(disp, (int(cf[idx, 0] * W), int(cf[idx, 1] * H)), 6, col, 2)

            if sp.state == "signing":
                cv2.rectangle(disp, (0, 0), (W - 1, H - 1), (0, 200, 255), 3)
            elif sp.state == "manual":
                cv2.rectangle(disp, (0, 0), (W - 1, H - 1), (200, 50, 200), 4)
            elif review_mode:
                cv2.rectangle(disp, (0, 0), (W - 1, H - 1), (50, 200, 50), 3)

            fps = float(np.mean(fpsd)) if fpsd else 0.0
            draw_hud(
                disp,
                sp,
                cm2,
                fps,
                cl,
                cc,
                rl,
                rc,
                r5,
                ct,
                hist,
                nc,
                args.start_threshold,
                dbg,
                sn,
                review_mode,
                type_buf,
                collector.total_saved,
            )

            cv2.imshow(win, disp)
            fpsd.append(1.0 / max(time.perf_counter() - t0, 1e-6))

            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue

            if type_buf is not None:
                if key == 13:
                    if type_buf and type_buf.strip():
                        typed_label = type_buf.strip().upper()
                        save_with_label(typed_label, corrected=True)
                        print(f"  [TYPED] Saved as: {typed_label}")
                    else:
                        type_buf = None
                elif key == 27:
                    type_buf = None
                elif key == 8:
                    type_buf = type_buf[:-1]
                elif 32 <= key < 127:
                    type_buf += chr(key).upper()
                continue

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
                        corrected = idx != 0
                        save_with_label(lbl, corrected=corrected)
                continue

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("s"), ord("S")):
                result = sp.manual_toggle()
                if result is not None:
                    do_classify(result)
            elif key in (ord("r"), ord("R")):
                tk.reset()
                fe.reset()
                sp.reset()
                hist.clear()
                cl = None
                cc = 0.0
                rl = None
                rc = 0.0
                r5 = []
                cf = None
                cm2 = 0.0
                sn = 0
                exit_review()
            elif key in (ord("c"), ord("C")):
                hist.clear()
            elif key in (ord("d"), ord("D")):
                dbg = not dbg
            elif key == 32:
                paused = not paused
            elif key in (43, 61):
                ct = min(0.95, ct + 0.05)
            elif key in (45, 95):
                ct = max(0.05, ct - 0.05)

    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        cv2.destroyAllWindows()
        print(f"\n[INFO] Total clips saved: {collector.total_saved}")
        print(f"[INFO] Data dir: {Path(args.collect_dir).resolve()}")
        print("[INFO] Done.")


if __name__ == "__main__":
    main()