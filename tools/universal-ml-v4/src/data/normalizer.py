"""
PoseNormalizer — Deterministic per-sample pose normalization for sign language.

Pipeline:
    1. Center by shoulder midpoint (per-frame, x/y only)
    2. Per-sample standard normalization (mean=0, std=1 per feature over time axis)

No learned parameters. Works identically during training and inference.
"""
import torch
from typing import Optional


class PoseNormalizer:
    """
    Normalizes a keypoint tensor of shape (T, V, C) where:
        T = number of frames
        V = number of landmarks (86 in our layout)
        C = coordinates per landmark (3: x, y, z)

    Steps:
        1. Shoulder centering: subtract midpoint of left/right shoulder (x, y only)
        2. Standard normalization: per-feature (V*C=258 features), computed over
           the time axis of this single sample
    """
    # Indices in our 86-point layout (POSE_SELECT = sorted([11,12,...]))
    # Index 0 → MediaPipe pose 11 (left shoulder)
    # Index 1 → MediaPipe pose 12 (right shoulder)
    SHOULDER_L_IDX = 0
    SHOULDER_R_IDX = 1

    def __call__(self, kp: torch.Tensor) -> torch.Tensor:
        """
        Normalize keypoints in-place-ish.

        Args:
            kp: (T, V, C) tensor of raw keypoint coordinates

        Returns:
            (T, V, C) tensor, centered and standardized
        """
        kp = kp.clone()  # Don't mutate original
        T, V, C = kp.shape

        # 1. Center by shoulder midpoint (x, y only)
        left_shoulder = kp[:, self.SHOULDER_L_IDX, :2]   # (T, 2)
        right_shoulder = kp[:, self.SHOULDER_R_IDX, :2]   # (T, 2)
        center = (left_shoulder + right_shoulder) / 2.0    # (T, 2)

        kp[:, :, 0] -= center[:, 0:1]  # Subtract center x from all landmarks
        kp[:, :, 1] -= center[:, 1:2]  # Subtract center y from all landmarks

        # 2. Per-sample standard normalization
        # Flatten to (T, V*C), normalize each feature independently over time
        flat = kp.reshape(T, V * C)            # (T, 258)
        mu = flat.mean(dim=0, keepdim=True)    # (1, 258)
        sd = flat.std(dim=0, keepdim=True) + 1e-6  # (1, 258)
        flat = (flat - mu) / sd
        
        return flat.reshape(T, V, C)           # Back to (T, 86, 3)
