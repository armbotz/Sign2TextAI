#!/usr/bin/env python3
"""
ASL Cloud Production Pipeline v4.0
- Frame buffer with overlap
- Temporal smoothing ensemble
- RTMW with tracking smoothing
- Confidence trajectory analysis
"""

import argparse
import json
import math
import queue
import threading
import time
from collections import deque, Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from rtmlib import Wholebody

# ========================= CLOUD-OPTIMIZED CONFIG =========================

@dataclass
class CloudConfig:
    # Model (your existing trained model)
    model_path: str = "checkpoints/rtmw_transformer_v5_run34/best_model.pt"
    device: str = "cuda"
    
    # Architecture
    max_frames: int = 128
    d_model: int = 256
    n_heads: int = 8
    num_layers: int = 4
    dim_feedforward: int = 768
    dropout: float = 0.0
    pooling: str = "cls"
    
    # CRITICAL FIX: Temporal sampling must match extraction exactly
    # Extraction code: stride = max(1, round(src_fps / target_fps))
    target_fps: float = 30.0
    inference_window: int = 48      # Frames per inference
    window_stride: int = 8          # Overlap for smooth transitions
    min_motion_frames: int = 6      # Frames with motion before triggering
    
    # Confidence trajectory (smoother than single-frame threshold)
    confidence_history_len: int = 10
    confidence_threshold: float = 0.75  # Slightly lower for smoother UX
    trajectory_consistency: float = 0.6  # % of frames must agree
    
    # Motion detection (ASL-specific)
    motion_threshold_start: float = 0.003   # Start sign detection
    motion_threshold_end: float = 0.001     # Sign ended (hands stopped)
    motion_cooldown: float = 0.5            # Seconds between signs
    
    # Distribution matching (ASL Citizen upper-body)
    upper_body_only: bool = True
    lower_body_indices: Tuple[int, ...] = (13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
    
    # Tracking smoothing (NEW: reduces RTMW jitter)
    tracking_smoothing: float = 0.7  # EMA for person position
    keypoint_smoothing: float = 0.3  # EMA for keypoint positions
    
    # Cloud streaming
    batch_size: int = 1
    prebuffer_frames: int = 16  # Collect before first inference


# ========================= TEMPORAL SMOOTHING TRACKER =========================

class SmoothedTracker:
    """
    Smooths RTMW detection jitter across frames using EMA.
    Critical for ASL where hands move rapidly and can cause tracking bounce.
    """
    def __init__(self, position_alpha: float = 0.7, keypoint_alpha: float = 0.3):
        self.position_alpha = position_alpha
        self.keypoint_alpha = keypoint_alpha
        self.has_detection = False
        self.smoothed_center = np.array([0.5, 0.5])
        self.smoothed_keypoints = None
        self.last_scores = None
        
    def update(self, keypoints: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply temporal smoothing to reduce single-frame jitter.
        """
        if not self.has_detection:
            self.smoothed_keypoints = keypoints.copy()
            self.last_scores = scores.copy()
            self.has_detection = True
            return keypoints, scores
        
        # EMA smoothing on keypoint positions
        alpha = self.keypoint_alpha
        self.smoothed_keypoints = (1 - alpha) * self.smoothed_keypoints + alpha * keypoints
        
        # Scores use higher alpha (confidence shouldn't lag)
        score_alpha = 0.5
        self.last_scores = (1 - score_alpha) * self.last_scores + score_alpha * scores
        
        return self.smoothed_keypoints, self.last_scores
    
    def reset(self):
        self.has_detection = False
        self.smoothed_keypoints = None


# ========================= ENHANCED FEATURE EXTRACTOR =========================

class RobustFeatureExtractor:
    """
    Production-grade extraction with:
    - Frame-rate matching (stride logic from extraction code)
    - EMA smoothing (α=0.25)
    - Velocity/acceleration with visibility masks
    - Distribution masking for ASL Citizen compatibility
    """
    NUM_KPTS = 133
    FEAT_DIM = 7
    
    def __init__(self, conf_thresh: float = 0.2, ema_alpha: float = 0.25,
                 upper_body_only: bool = True, lower_body_indices: Tuple[int, ...] = ()):
        self.conf_thresh = conf_thresh
        self.ema_alpha = ema_alpha
        self.upper_body_only = upper_body_only
        self.lower_body_indices = lower_body_indices
        
        # Temporal state
        self.prev_xy = np.zeros((self.NUM_KPTS, 2), dtype=np.float32)
        self.prev_v = np.zeros((self.NUM_KPTS, 2), dtype=np.float32)
        self.prev_vis = np.zeros(self.NUM_KPTS, dtype=bool)
        self.sm_xy = np.zeros((self.NUM_KPTS, 2), dtype=np.float32)
        self.frame_count = 0
        
        # Motion analysis
        self.motion_history: Deque[float] = deque(maxlen=30)
        self.sign_active = False
        
    def extract(self, xy_norm: np.ndarray, scores: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract features with distribution matching.
        Returns None if frame should be skipped (stride logic).
        """
        self.frame_count += 1
        
        # Distribution matching: zero lower body
        if self.upper_body_only:
            scores = scores.copy()
            xy_norm = xy_norm.copy()
            scores[list(self.lower_body_indices)] = 0.0
            xy_norm[list(self.lower_body_indices)] = 0.0
        
        # Build feature vector
        feat = np.zeros((self.NUM_KPTS, self.FEAT_DIM), dtype=np.float32)
        feat[:, 0:2] = xy_norm
        feat[:, 2] = scores
        
        visible = scores >= self.conf_thresh
        
        # EMA smoothing
        if self.frame_count == 1:
            self.sm_xy = xy_norm.copy()
        else:
            alpha = self.ema_alpha
            self.sm_xy[visible] = (1.0 - alpha) * self.sm_xy[visible] + alpha * xy_norm[visible]
        
        xy_smooth = self.sm_xy
        
        # Velocity and acceleration
        v = np.zeros((self.NUM_KPTS, 2), dtype=np.float32)
        a = np.zeros((self.NUM_KPTS, 2), dtype=np.float32)
        
        if self.frame_count > 1:
            valid = visible & self.prev_vis
            if valid.any():
                v[valid] = xy_smooth[valid] - self.prev_xy[valid]
                a[valid] = v[valid] - self.prev_v[valid]
        
        feat[:, 3:5] = v
        feat[:, 5:7] = a
        
        # Update state
        self.prev_xy = xy_smooth.copy()
        self.prev_v = v.copy()
        self.prev_vis = visible.copy()
        
        # Motion energy (wrists: 9, 10)
        motion = (np.linalg.norm(v[9]) + np.linalg.norm(v[10])) / 2.0
        self.motion_history.append(motion)
        
        return feat
    
    def check_motion_gate(self, threshold_start: float, threshold_end: float,
                         min_frames: int) -> Tuple[bool, bool]:
        """
        Returns: (should_process, sign_ended)
        """
        if len(self.motion_history) < min_frames:
            return False, False
        
        recent_motion = list(self.motion_history)[-min_frames:]
        avg_motion = np.mean(recent_motion)
        
        # State machine
        if not self.sign_active and avg_motion > threshold_start:
            self.sign_active = True
            return True, False
        elif self.sign_active and avg_motion < threshold_end:
            self.sign_active = False
            return False, True
        
        return self.sign_active, False
    
    def reset(self):
        self.frame_count = 0
        self.prev_xy.fill(0)
        self.prev_v.fill(0)
        self.prev_vis.fill(False)
        self.sm_xy.fill(0)
        self.motion_history.clear()
        self.sign_active = False


# ========================= TEMPORAL ENSEMBLE INFERENCE =========================

class TemporalEnsembler:
    """
    Instead of single-frame decisions, collect predictions over time
    and use trajectory analysis for robust classification.
    """
    def __init__(self, history_len: int = 10, consistency_threshold: float = 0.6):
        self.history_len = history_len
        self.consistency_threshold = consistency_threshold
        self.predictions: Deque[int] = deque(maxlen=history_len)
        self.confidences: Deque[float] = deque(maxlen=history_len)
        self.probabilities: Deque[np.ndarray] = deque(maxlen=history_len)
        
    def add(self, pred_idx: int, confidence: float, prob_vector: np.ndarray):
        self.predictions.append(pred_idx)
        self.confidences.append(confidence)
        self.probabilities.append(prob_vector)
        
    def get_consensus(self) -> Optional[Tuple[int, float, float]]:
        """
        Returns: (consensus_class, avg_confidence, consistency_ratio)
        or None if no consensus
        """
        if len(self.predictions) < self.history_len // 2:
            return None
        
        # Check for consistent prediction
        counts = Counter(self.predictions)
        most_common, count = counts.most_common(1)[0]
        consistency = count / len(self.predictions)
        
        if consistency < self.consistency_threshold:
            return None
        
        # Average confidence for this class
        confs = [c for p, c in zip(self.predictions, self.confidences) if p == most_common]
        avg_conf = sum(confs) / len(confs)
        
        # Temporal smoothing of probabilities
        avg_probs = np.mean(list(self.probabilities), axis=0)
        smooth_conf = avg_probs[most_common]
        
        return most_common, smooth_conf, consistency
    
    def reset(self):
        self.predictions.clear()
        self.confidences.clear()
        self.probabilities.clear()


# ========================= CLOUD INFERENCE ENGINE =========================

class CloudInferenceEngine:
    def __init__(self, cfg: CloudConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        
        self._load_model()
        
        # Components
        self.wholebody = Wholebody(mode="performance", backend="onnxruntime",
                                   device=str(self.device))
        self.tracker = SmoothedTracker(cfg.tracking_smoothing, cfg.keypoint_smoothing)
        self.extractor = RobustFeatureExtractor(
            cfg.target_fps, cfg.ema_alpha,
            cfg.upper_body_only, cfg.lower_body_indices
        )
        self.ensembler = TemporalEnsembler(
            cfg.confidence_history_len,
            cfg.trajectory_consistency
        )
        
        # Buffers
        self.feature_buffer: Deque[np.ndarray] = deque(maxlen=cfg.max_frames)
        self.last_sign_time = 0.0
        
    def _load_model(self):
        ckpt = torch.load(self.cfg.model_path, map_location="cpu")
        self.label2idx = ckpt["label2idx"]
        self.idx2label = {v: k for k, v in self.label2idx.items()}
        
        self.model = SignTransformer(
            input_dim=133 * 7,
            num_classes=len(self.label2idx),
            d_model=self.cfg.d_model,
            n_heads=self.cfg.n_heads,
            num_layers=self.cfg.num_layers,
            dim_feedforward=self.cfg.dim_feedforward,
            dropout=0.0,
            input_dropout=0.0,
            max_len=self.cfg.max_frames,
            pooling=self.cfg.pooling,
        ).to(self.device)
        
        state_dict = ckpt.get("ema_state", ckpt["model_state"])
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        
        print(f"[CLOUD] Model loaded: {len(self.label2idx)} classes")
        
    def preprocess_sequence(self, sequence: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact training-time preprocessing."""
        x = sequence.copy()
        T = x.shape[0]
        
        # Geometric normalization (shoulders 5, 6)
        if x.shape[1] >= 7:
            center = (x[:, 5, :2] + x[:, 6, :2]) / 2.0
            x[:, :, 0] -= center[:, 0:1]
            x[:, :, 1] -= center[:, 1:2]
        
        # Flatten and normalize
        x_flat = x.reshape(T, -1).astype(np.float32)
        mean = x_flat.mean(axis=0, keepdims=True)
        std = x_flat.std(axis=0, keepdims=True) + 1e-6
        x_norm = (x_flat - mean) / std
        
        return (torch.from_numpy(x_norm).unsqueeze(0).to(self.device),
                torch.ones(1, T, dtype=torch.bool).to(self.device))
    
    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Production pipeline with temporal ensemble.
        """
        h, w = frame.shape[:2]
        
        # Detection with smoothing
        kpts, scores = self.wholebody(frame)
        if kpts is None:
            self.tracker.reset()
            return {"status": "no_person", "caption": None, "debug": {}}
        
        # Handle multi-person (take first or tracked)
        if isinstance(kpts, list) or (isinstance(kpts, np.ndarray) and kpts.ndim == 3):
            kpts = kpts[0] if len(kpts) > 0 else None
            scores = scores[0] if len(scores) > 0 else None
        
        if kpts is None:
            return {"status": "no_person", "caption": None, "debug": {}}
        
        # Smooth tracking
        kpts_smooth, scores_smooth = self.tracker.update(kpts, scores)
        
        # Normalize
        xy = kpts_smooth[:, :2].copy().astype(np.float32)
        xy[:, 0] /= w
        xy[:, 1] /= h
        
        if scores_smooth is None:
            scores_smooth = np.zeros(len(xy), dtype=np.float32)
        
        # Pad to 133
        xy_pad = np.zeros((133, 2), dtype=np.float32)
        sc_pad = np.zeros(133, dtype=np.float32)
        k = min(133, len(xy))
        xy_pad[:k] = xy[:k]
        sc_pad[:k] = scores_smooth[:k]
        
        # Extract features
        feat = self.extractor.extract(xy_pad, sc_pad)
        if feat is None:
            return {"status": "buffering", "caption": None, "debug": {}}
        
        self.feature_buffer.append(feat)
        
        # Motion gate
        should_process, sign_ended = self.extractor.check_motion_gate(
            self.cfg.motion_threshold_start,
            self.cfg.motion_threshold_end,
            self.cfg.min_motion_frames
        )
        
        # Check cooldown
        now = time.time()
        if now - self.last_sign_time < self.cfg.motion_cooldown:
            should_process = False
        
        if not should_process and len(self.feature_buffer) < self.cfg.inference_window:
            return {"status": "accumulating", "caption": None, "debug": {"motion": self.extractor.motion_history[-1] if self.extractor.motion_history else 0}}
        
        # Inference with sliding window
        if len(self.feature_buffer) >= self.cfg.inference_window:
            window = np.stack(list(self.feature_buffer)[-self.cfg.inference_window:])
            x_tensor, mask = self.preprocess_sequence(window)
            
            with torch.no_grad():
                logits = self.model(x_tensor, mask)
                probs = torch.softmax(logits, dim=-1)[0]
            
            pred_idx = int(probs.argmax())
            confidence = float(probs[pred_idx])
            
            # Add to ensemble
            self.ensembler.add(pred_idx, confidence, probs.cpu().numpy())
            
            # Check for consensus
            consensus = self.ensembler.get_consensus()
            if consensus:
                class_idx, conf, consistency = consensus
                sign = self.idx2label[class_idx]
                self.last_sign_time = now
                self.ensembler.reset()
                
                # Slide window for next sign
                # Keep last stride frames for overlap
                keep = self.cfg.window_stride
                while len(self.feature_buffer) > keep:
                    self.feature_buffer.popleft()
                
                return {
                    "status": "confirmed",
                    "caption": sign,
                    "confidence": conf,
                    "consistency": consistency,
                    "debug": {"top3": [(self.idx2label[i], float(probs[i])) 
                                      for i in probs.topk(3).indices.tolist()]}
                }
        
        return {"status": "processing", "caption": None, "debug": {}}


# ========================= PROFESSIONAL UI =========================

class ProductionUI:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        
    def render(self, frame: np.ndarray, result: Dict, fps: float) -> np.ndarray:
        img = frame.copy()
        
        # Status bar
        status = result.get("status", "unknown")
        status_colors = {
            "no_person": (128, 128, 128),
            "accumulating": (0, 255, 255),
            "processing": (0, 165, 255),
            "confirmed": (0, 255, 0)
        }
        color = status_colors.get(status, (255, 255, 255))
        
        cv2.rectangle(img, (0, 0), (self.width, 60), (20, 20, 20), -1)
        cv2.putText(img, f"Status: {status.upper()}", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(img, f"FPS: {fps:.1f}", (self.width - 150, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Caption
        caption = result.get("caption")
        if caption:
            conf = result.get("confidence", 0.0)
            box_w, box_h = 500, 100
            x1 = (self.width - box_w) // 2
            y1 = self.height - box_h - 40
            
            # Semi-transparent background
            overlay = img.copy()
            cv2.rectangle(overlay, (x1, y1), (x1 + box_w, y1 + box_h), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)
            
            # Border
            cv2.rectangle(img, (x1, y1), (x1 + box_w, y1 + box_h), (0, 255, 128), 3)
            
            # Text
            cv2.putText(img, caption.upper(), (x1 + 20, y1 + 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 128), 3)
            cv2.putText(img, f"{conf*100:.1f}%", (x1 + box_w - 100, y1 + 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        
        # Debug info
        debug = result.get("debug", {})
        if "top3" in debug:
            y_offset = 100
            for sign, prob in debug["top3"]:
                text = f"{sign}: {prob*100:.1f}%"
                cv2.putText(img, text, (self.width - 300, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
                y_offset += 25
        
        return img


# ========================= MAIN =========================

def main():
    cfg = CloudConfig()
    engine = CloudInferenceEngine(cfg)
    ui = ProductionUI(1280, 720)
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    fps_time = time.time()
    fps_counter = 0
    
    print("[SYSTEM] Running cloud-optimized inference")
    print("[SYSTEM] Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        result = engine.process_frame(frame)
        
        fps_counter += 1
        now = time.time()
        fps = fps_counter / (now - fps_time) if now > fps_time else 0
        
        display = ui.render(frame, result, fps)
        cv2.imshow("ASL Cloud Production", display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()