import base64
import json
import logging
import os
import sys
import tempfile
import time
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from cachetools import LRUCache

logger = logging.getLogger("asl_inference")


POSE_SELECT = sorted([11, 12, 13, 14, 15, 16, 23, 24])
FACE_SELECT = sorted([
    336, 296, 334, 293, 300, 107, 66, 105, 63, 70,
    362, 263, 386, 374, 33, 133, 159, 145,
    61, 291, 37, 0, 267, 40, 270, 17, 84, 314, 181, 405, 146, 375,
    152, 10, 234, 454,
])

NUM_POSE = len(POSE_SELECT)
NUM_FACE = len(FACE_SELECT)
NUM_HAND = 21
NUM_NODES = NUM_POSE + NUM_FACE + NUM_HAND * 2


class ASLInferenceService:
    def __init__(self):
        self.repo_root = Path(__file__).resolve().parents[3]
        self.tools_root = self.repo_root / "tools" / "universal-ml-v4"

        self.enabled = os.environ.get("ASL_API_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")
        self.device_name = os.environ.get("ASL_DEVICE", "cuda")
        self.min_frames = int(os.environ.get("ASL_MIN_FRAMES", "8"))
        self.max_frames = int(os.environ.get("ASL_MAX_FRAMES", "64"))
        self.frame_stride = max(1, int(os.environ.get("ASL_FRAME_STRIDE", "2")))

        self.config_path = Path(os.environ.get(
            "ASL_MODEL_CONFIG",
            str(self.tools_root / "config" / "asl_signnet_v16a_ctr_conformer_best.yaml"),
        ))
        self.checkpoint_path = Path(os.environ.get(
            "ASL_MODEL_CHECKPOINT",
            str(
                self.tools_root
                / "experiments"
                / "2026-03-08"
                / "asl_signnet_v16a_ctr_v001"
                / "checkpoints"
                / "best_val_Accuracy.ckpt"
            ),
        ))
        self.vocab_path = Path(os.environ.get(
            "ASL_GLOSS_VOCAB",
            str(self.repo_root / "data" / "training_ready" / "asl_citizen_arrow" / "gloss_vocab.json"),
        ))

        self._loaded = False
        self._load_error: Optional[str] = None
        self._torch = None
        self._model = None
        self._normalizer = None
        self._feature_modules: List[Any] = []
        self._expected_channels = 28
        self._id_to_gloss: Dict[int, str] = {}
        self._holistic = None
        self._mp = None
        self._mp_lock = threading.Lock()
        self._landmark_cache = LRUCache(maxsize=1024)

    def health(self) -> Dict[str, Any]:
        ok, err = self.ensure_loaded()
        return {
            "enabled": self.enabled,
            "ready": ok,
            "error": err,
            "configPath": str(self.config_path),
            "checkpointPath": str(self.checkpoint_path),
            "vocabPath": str(self.vocab_path),
            "device": self.device_name,
            "minFrames": self.min_frames,
            "maxFrames": self.max_frames,
            "frameStride": self.frame_stride,
            "vocabSize": len(self._id_to_gloss),
        }

    def ensure_loaded(self) -> Tuple[bool, Optional[str]]:
        if not self.enabled:
            return False, "ASL API is disabled by ASL_API_ENABLED=false"
        if self._loaded:
            return True, None
        if self._load_error:
            return False, self._load_error
        try:
            self._lazy_load()
            self._loaded = True
            return True, None
        except Exception as e:
            self._load_error = f"{type(e).__name__}: {e}"
            logger.exception("ASL model load failed")
            return False, self._load_error

    def _lazy_load(self):
        if str(self.tools_root) not in sys.path:
            sys.path.insert(0, str(self.tools_root))

        import yaml
        import torch
        import mediapipe as mp
        import src.model.layers.blocks  # noqa: F401
        from src.core.registry import Registry
        from src.data.normalizer import PoseNormalizer
        from src.model.builder import ModelBuilder

        self._torch = torch
        self._mp = mp

        if not self.config_path.exists():
            raise FileNotFoundError(f"ASL config missing: {self.config_path}")
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"ASL checkpoint missing: {self.checkpoint_path}")
        if not self.vocab_path.exists():
            raise FileNotFoundError(f"ASL vocabulary missing: {self.vocab_path}")

        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        input_shape = tuple(1 if x is None else int(x) for x in config.get("data", {}).get("input_shape", [1, 64, 86, 28]))
        configured_in_dim = int(input_shape[-1])

        self.device_name = "cuda" if self.device_name == "cuda" and torch.cuda.is_available() else "cpu"
        device = torch.device(self.device_name)
        logger.info(f"ASL Inference initialized on device: {self.device_name.upper()}")

        checkpoint = torch.load(str(self.checkpoint_path), map_location="cpu")
        state = checkpoint.get("state_dict", checkpoint)
        ckpt_in_dim = None
        if isinstance(state, dict):
            bn_w = state.get("0.bn.weight")
            if bn_w is not None and hasattr(bn_w, "shape") and len(bn_w.shape) == 1:
                ckpt_in_dim = int(bn_w.shape[0])

        if ckpt_in_dim and ckpt_in_dim != configured_in_dim:
            logger.warning(
                "Config channel dim (%d) mismatches checkpoint dim (%d). "
                "Adapting model in_dim for serving.",
                configured_in_dim,
                ckpt_in_dim,
            )

            def _rewrite_in_dim(node):
                if isinstance(node, dict):
                    out = {}
                    for k, v in node.items():
                        if k == "in_dim" and isinstance(v, int) and v == configured_in_dim:
                            out[k] = ckpt_in_dim
                        else:
                            out[k] = _rewrite_in_dim(v)
                    # ParallelStreamsBlock defaults to in_dim=28 internally if not provided.
                    # Force it to match checkpoint channel width to avoid sub-stream dry-run mismatches.
                    if out.get("type") == "ParallelStreamsBlock":
                        out["in_dim"] = ckpt_in_dim
                    return out
                if isinstance(node, list):
                    return [_rewrite_in_dim(x) for x in node]
                return node

            config["model"] = _rewrite_in_dim(config["model"])
            mutable_shape = list(input_shape)
            mutable_shape[-1] = ckpt_in_dim
            input_shape = tuple(mutable_shape)

        self._expected_channels = int(input_shape[-1])
        model = ModelBuilder().build_model(config["model"], input_shape=input_shape)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            logger.warning("ASL checkpoint missing keys: %d", len(missing))
        if unexpected:
            logger.warning("ASL checkpoint unexpected keys: %d", len(unexpected))
        model.to(device)
        model.eval()
        self._model = model

        normalize_mode = str(config.get("data", {}).get("normalize", "center_only"))
        self._normalizer = PoseNormalizer(mode=normalize_mode)

        self._feature_modules = []
        for feature_conf in config.get("data", {}).get("feature_engineering", []) or []:
            cls = Registry.get("layers", feature_conf["type"])
            mod = cls(feature_conf)
            mod.to(device)
            mod.eval()
            self._feature_modules.append(mod)

        gloss_to_id = json.loads(self.vocab_path.read_text(encoding="utf-8"))
        
        # Build Whitelist from ASL Citizen CSVs (Source of Truth)
        # This ensures we only show signs that were in the original isolated sign dataset.
        asl_citizen_glosses = set()
        csv_dir = self.repo_root / "data" / "ASLCitizen" / "ASL_Citizen" / "splits"
        for split in ["train", "val", "test"]:
            p = csv_dir / f"{split}.csv"
            if p.exists():
                try:
                    df = pd.read_csv(p)
                    col = "Gloss" if "Gloss" in df.columns else "GLOSS"
                    if col in df.columns:
                        asl_citizen_glosses.update(df[col].dropna().str.upper().str.strip().unique())
                except Exception as e:
                    logger.warning(f"Error reading ASL Citizen CSV {p.name}: {e}")

        # Map non-ASL Citizen glosses to an empty string (masking them)
        # Special tokens like <unk> and <blank> are preserved.
        self._id_to_gloss = {}
        for gloss_str, class_id in gloss_to_id.items():
            g_upper = str(gloss_str).upper().strip()
            if g_upper in asl_citizen_glosses or (g_upper.startswith("<") and g_upper.endswith(">")):
                self._id_to_gloss[int(class_id)] = str(gloss_str)
            else:
                self._id_to_gloss[int(class_id)] = ""

        self._holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def predict_media_bytes(self, payload: bytes, content_type: str = "", top_k: int = 5) -> Dict[str, Any]:
        started = time.time()
        ok, err = self.ensure_loaded()
        if not ok:
            raise RuntimeError(err or "ASL service not loaded")

        frames = self._decode_payload_to_frames(payload, content_type=content_type)
        if not frames:
            raise ValueError("No decodable frames in upload")
        result = self.predict_frames(frames, top_k=top_k)
        result["latencyMs"] = int((time.time() - started) * 1000)
        return result

    def predict_frames(self, frames_bgr: List[np.ndarray], top_k: int = 5) -> Dict[str, Any]:
        torch = self._torch
        if torch is None:
            raise RuntimeError("Torch not loaded")
        kp = self._frames_to_features(frames_bgr)
        if kp is None or kp.size == 0:
            raise ValueError("Unable to extract landmarks")

        if kp.shape[0] < self.min_frames:
            pad = np.repeat(kp[-1:, :, :], self.min_frames - kp.shape[0], axis=0)
            kp = np.concatenate([kp, pad], axis=0)
        if kp.shape[0] > self.max_frames:
            idx = np.linspace(0, kp.shape[0] - 1, self.max_frames).astype(np.int32)
            kp = kp[idx]

        x = torch.from_numpy(kp).float()
        x = self._normalizer(x)
        x = x.unsqueeze(0).to(self.device_name)

        with torch.no_grad():
            for mod in self._feature_modules:
                x = mod(x)

            if x.shape[-1] < self._expected_channels:
                pad = torch.zeros((x.shape[0], x.shape[1], x.shape[2], self._expected_channels - x.shape[-1]), device=x.device, dtype=x.dtype)
                x = torch.cat([x, pad], dim=-1)
            elif x.shape[-1] > self._expected_channels:
                x = x[..., :self._expected_channels]

            logits = self._model(x)
            if logits.dim() > 2:
                dims = tuple(range(1, logits.dim() - 1))
                logits = logits.mean(dim=dims)
            if logits.dim() == 1:
                logits = logits.unsqueeze(0)

            probs = torch.softmax(logits, dim=-1)
            k = max(1, min(int(top_k or 5), probs.shape[-1]))
            vals, idx = torch.topk(probs, k=k, dim=-1)

        top = []
        for score, class_id in zip(vals[0].cpu().tolist(), idx[0].cpu().tolist()):
            top.append({
                "classId": int(class_id),
                "gloss": self._id_to_gloss.get(int(class_id), f"<id:{class_id}>"),
                "confidence": float(score),
            })

        best = top[0]
        return {
            "prediction": best["gloss"],
            "classId": best["classId"],
            "confidence": best["confidence"],
            "topK": top,
            "modelVersion": self.checkpoint_path.name,
            "numFrames": int(kp.shape[0]),
        }

    def _decode_payload_to_frames(self, payload: bytes, content_type: str = "") -> List[np.ndarray]:
        content_type = (content_type or "").lower()
        if "image" in content_type:
            arr = np.frombuffer(payload, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return [img] if img is not None else []

        suffix = ".mp4"
        if "webm" in content_type:
            suffix = ".webm"
        elif "quicktime" in content_type or "mov" in content_type:
            suffix = ".mov"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
            tf.write(payload)
            temp_path = tf.name

        try:
            cap = cv2.VideoCapture(temp_path)
            frames: List[np.ndarray] = []
            frame_idx = 0
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % self.frame_stride == 0:
                    frames.append(frame)
                frame_idx += 1
                if len(frames) >= self.max_frames:
                    break
            cap.release()
            return frames
        finally:
            try:
                os.remove(temp_path)
            except Exception:
                pass

    def decode_base64_image(self, image_b64: str) -> Optional[np.ndarray]:
        if not image_b64:
            return None
        raw = image_b64
        if "," in raw and raw.startswith("data:"):
            raw = raw.split(",", 1)[1]
        try:
            blob = base64.b64decode(raw)
        except Exception:
            return None
        arr = np.frombuffer(blob, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def _frames_to_features(self, frames_bgr: List[np.ndarray]) -> np.ndarray:
        coords_all: List[np.ndarray] = []
        conf_all: List[np.ndarray] = []

        for frame in frames_bgr:
            if frame is None:
                continue
            
            # Hash the raw bytes to bypass Mediapipe for overlapping sliding-window frames
            h = hash(frame.tobytes())
            
            if h in self._landmark_cache:
                coords, conf = self._landmark_cache[h]
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                with self._mp_lock:
                    results = self._holistic.process(rgb)
                coords, conf = self._extract_frame_landmarks(results)
                self._landmark_cache[h] = (coords, conf)

            coords_all.append(coords)
            conf_all.append(conf)

        if not coords_all:
            return np.zeros((0, NUM_NODES, 7), dtype=np.float32)

        coords = np.stack(coords_all, axis=0).astype(np.float32)
        conf = np.stack(conf_all, axis=0).astype(np.float32)

        vel = np.zeros_like(coords)
        if coords.shape[0] > 1:
            vel[1:] = coords[1:] - coords[:-1]

        return np.concatenate([coords, vel, conf[..., np.newaxis]], axis=-1).astype(np.float32)

    def _extract_frame_landmarks(self, results: Any) -> Tuple[np.ndarray, np.ndarray]:
        coords = np.zeros((NUM_NODES, 3), dtype=np.float32)
        conf = np.ones((NUM_NODES,), dtype=np.float32)

        pose = getattr(results, "pose_landmarks", None)
        if pose and pose.landmark:
            for out_i, src_i in enumerate(POSE_SELECT):
                if src_i < len(pose.landmark):
                    p = pose.landmark[src_i]
                    coords[out_i] = [p.x, p.y, p.z]
                    conf[out_i] = float(getattr(p, "visibility", 1.0))
                else:
                    conf[out_i] = 0.0
        else:
            conf[:NUM_POSE] = 0.0

        face = getattr(results, "face_landmarks", None)
        face_start = NUM_POSE
        if face and face.landmark:
            for j, src_i in enumerate(FACE_SELECT):
                if src_i < len(face.landmark):
                    p = face.landmark[src_i]
                    coords[face_start + j] = [p.x, p.y, p.z]
                else:
                    conf[face_start + j] = 0.0
        else:
            conf[face_start:face_start + NUM_FACE] = 0.0

        l_start = NUM_POSE + NUM_FACE
        left = getattr(results, "left_hand_landmarks", None)
        if left and left.landmark:
            for i in range(NUM_HAND):
                if i < len(left.landmark):
                    p = left.landmark[i]
                    coords[l_start + i] = [p.x, p.y, p.z]
                else:
                    conf[l_start + i] = 0.0
        else:
            conf[l_start:l_start + NUM_HAND] = 0.0

        r_start = l_start + NUM_HAND
        right = getattr(results, "right_hand_landmarks", None)
        if right and right.landmark:
            for i in range(NUM_HAND):
                if i < len(right.landmark):
                    p = right.landmark[i]
                    coords[r_start + i] = [p.x, p.y, p.z]
                else:
                    conf[r_start + i] = 0.0
        else:
            conf[r_start:r_start + NUM_HAND] = 0.0

        return coords, conf
