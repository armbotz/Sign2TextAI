"""
PoseNormalizer — Deterministic per-sample pose normalization for sign language.

Pipeline:
    1. Center by shoulder midpoint (per-frame, x/y only — channels 0,1)
    2. Optionally: per-sample standard normalization (mean=0, std=1 per feature)

No learned parameters. Works identically during training and inference.

Supports 3-channel (x,y,z) and 7-channel (x,y,z,vx,vy,vz,conf) inputs.
"""
import torch


class PoseNormalizer:
    """
    Normalizes a keypoint tensor of shape (T, V, C) where:
        T = number of frames
        V = number of landmarks (86 in our layout)
        C = channels per landmark (3 or 7)

    Channels layout (when C=7): [x, y, z, vx, vy, vz, confidence]
    - Centering only affects x (ch 0) and y (ch 1)
    - Velocity is already a relative diff, not affected by centering
    - Confidence is never modified

    Modes:
        'center_only': Shoulder centering only. Preserves spatial scale.
        'full': Shoulder centering + per-sample standard normalization.
    """
    # Indices in our 86-point layout (POSE_SELECT = sorted([11,12,...]))
    # Index 0 → MediaPipe pose 11 (left shoulder)
    # Index 1 → MediaPipe pose 12 (right shoulder)
    SHOULDER_L_IDX = 0
    SHOULDER_R_IDX = 1

    def __init__(self, mode: str = "center_only"):
        if mode not in ("center_only", "full"):
            raise ValueError(f"Unknown PoseNormalizer mode: {mode}. Use 'center_only' or 'full'.")
        self.mode = mode

    def __call__(self, kp: torch.Tensor) -> torch.Tensor:
        """
        Normalize keypoints.

        Args:
            kp: (T, V, C) tensor — C can be 3 (x,y,z) or 7 (x,y,z,vx,vy,vz,conf)

        Returns:
            (T, V, C) tensor, centered (and optionally standardized)
        """
        kp = kp.clone()  # Don't mutate original
        T, V, C = kp.shape

        # 1. Center by shoulder midpoint (x, y only — channels 0 and 1)
        left_shoulder = kp[:, self.SHOULDER_L_IDX, :2]   # (T, 2)
        right_shoulder = kp[:, self.SHOULDER_R_IDX, :2]   # (T, 2)
        center = (left_shoulder + right_shoulder) / 2.0    # (T, 2)

        kp[:, :, 0] -= center[:, 0:1]  # Subtract center x from all landmarks
        kp[:, :, 1] -= center[:, 1:2]  # Subtract center y from all landmarks
        # Note: velocity (ch 3,4) is frame diff — already relative, unaffected by centering
        # Note: confidence (ch 6) is never modified

        if self.mode == "full":
            # 2. Per-sample standard normalization
            # Normalize coordinate channels (x,y,z and vx,vy,vz), NOT confidence
            norm_channels = min(C, 6)  # First 6 channels (or all if C<=6)
            flat = kp[:, :, :norm_channels].reshape(T, V * norm_channels)
            mu = flat.mean(dim=0, keepdim=True)
            sd = flat.std(dim=0, keepdim=True) + 1e-6
            flat = (flat - mu) / sd
            kp[:, :, :norm_channels] = flat.reshape(T, V, norm_channels)

        return kp
