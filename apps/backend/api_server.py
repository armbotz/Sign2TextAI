#!/usr/bin/env python3
"""
api_server.py — FastAPI wrapper for ASL Real-Time Translation (Website Edition)

v3.1 — RESTART-SAFE with MODEL CACHING

Continuous sign detection → classification → translation with zero interruption.
No review mode, no data collection — pure inference for the user-facing product.

RESTART ARCHITECTURE:
    First start:  Load model + RTMW (slow, ~10s) → open camera → run loop
    Stop:         Kill loop → release camera → KEEP model + RTMW cached
    Second start: Reuse cached model + RTMW (instant) → open camera → run loop

    Model + RTMW are only released on server shutdown (lifespan exit),
    NOT on stop(). This makes stop→start nearly instant.

ARCHITECTURE:
    ┌─────────────────────────────────────────────────┐
    │  FastAPI (main thread / uvicorn)                │
    │                                                 │
    │  GET  /video_feed  → MJPEG stream               │
    │  GET  /stream      → SSE (sign/translate/state) │
    │  GET  /status      → JSON snapshot              │
    │  POST /start       → launch pipeline            │
    │  POST /stop        → stop pipeline              │
    │  POST /manual_sign → toggle [S] recording       │
    │  POST /clear       → clear translations         │
    │  POST /reset       → full reset                 │
    │  POST /threshold   → adjust confidence          │
    └─────────┬───────────────────────────┬───────────┘
              │                           │
              ▼                           ▼
    ┌──────────────────┐     ┌─────────────────────┐
    │ InferencePipeline│     │  SSE Event Bus       │
    │ (background      │────▶│  (thread → async)    │
    │  thread)         │     │                      │
    │                  │     │  Subscribers get      │
    │  Camera    [new] │     │  JSON events via      │
    │  RTMW    [cached]│     │  queue.Queue          │
    │  Model   [cached]│     └─────────────────────┘
    │  PersonTracker   │
    │  FeatureExtractor│
    │  SignSpotter     │
    │  GlossBuffer     │
    │  SentenceDetector│
    │  OllamaTranslator│
    └──────────────────┘

USAGE:
    python api_server.py
    python api_server.py --port 8000 --host 0.0.0.0 --checkpoint "path/to/best_model.pt"
    python api_server.py --auto_start

REQUIRES:
    pip install fastapi uvicorn python-multipart
    (plus all dependencies from new_Inference.py)
"""

import argparse
import asyncio
import json
import logging
import queue
import threading
import time
import traceback
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import cv2
import numpy as np
import torch
import uuid
import requests
from aiortc import RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ─────────────────────────────────────────────────────────────────────
# Import everything from the inference module — no logic duplication
# ─────────────────────────────────────────────────────────────────────
import sys
import os
import threading
import time

# Import webcam_pro_final as inf instead of new_Inference
backend_dir = os.path.dirname(os.path.abspath(__file__))
tools_dir = os.path.abspath(os.path.join(backend_dir, "..", "..", "tools", "kokos_model_code_checkpoint"))
if tools_dir not in sys.path:
    sys.path.append(tools_dir)

import webcam_pro_final as inf

# --- Default constants (env-driven for Docker / prod) ---
inf.DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
inf.DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
inf.SENTENCE_REST_FRAMES = int(os.getenv("SENTENCE_REST_FRAMES", "15"))
inf.SENTENCE_MIN_SIGNS = int(os.getenv("SENTENCE_MIN_SIGNS", "2"))

# --- Mocking missing classes ---
class MockGlossBuffer:
    def __init__(self):
        self.is_active = True
        self.current_gloss = []
        self.current_gloss_str = ""
        self.translations = []
        self.last_translation = None
        self.size = 0

    def add(self, label, conf):
        self.current_gloss.append(label)
        self.current_gloss_str = " ".join(self.current_gloss)
        self.size = len(self.current_gloss)
        return True

    def flush(self):
        tokens = list(self.current_gloss)
        self.clear()
        return tokens

    def clear(self):
        self.current_gloss.clear()
        self.current_gloss_str = ""
        self.size = 0

    def add_translation(self, text):
        self.translations.append(text)
        self.last_translation = text

class MockSentenceBoundaryDetector:
    def __init__(self, rest_frames_threshold=15, min_signs=2):
        self.rest_frames_threshold = rest_frames_threshold

    def notify_sign_added(self):
        pass

    def update(self, hands_raised, motion, gloss_size):
        # Mock triggering a sentence boundary every 3 signs
        return gloss_size >= 3

    def reset(self):
        pass

class OllamaTranslator:
    """
    Real Ollama translator using the requests library.
    Communicates with local Ollama service (default: http://localhost:11434).
    """
    def __init__(self, url=inf.DEFAULT_OLLAMA_URL, model=inf.DEFAULT_OLLAMA_MODEL, timeout=15.0):
        self.url = url
        self.model = model
        self.timeout = timeout
        self.is_available = False
        self.is_translating = False

    def check_availability(self):
        try:
            resp = requests.get(f"{self.url}/api/tags", timeout=2.0)
            self.is_available = resp.status_code == 200
        except:
            self.is_available = False

    def translate_async(self, tokens, callback):
        def _run():
            self.is_translating = True
            prompt = (
                "You are an expert American Sign Language (ASL) to English translator. "
                "ASL is a visual-spatial language, NOT signed English. "
                "Translate the following ASL gloss sequence into one natural, fluent English sentence.\n"
                "Rules:\n"
                "- Handle Time-Topic-Comment and Object-Subject-Verb (OSV) word order (e.g., 'STORE ME GO' -> 'I am going to the store.').\n"
                "- Restore omitted English articles (a, an, the) and linking verbs (is, am, are, was, were) when grammatically needed.\n"
                "- Preserve tense set by temporal markers at the start (e.g., YESTERDAY, TOMORROW, FUTURE).\n"
                "- Respect any non-manual marker tags if present (e.g., [Q_YN] yes/no question, [Q_WH] wh-question, [NEG] negation).\n"
                "- Do not add any preamble or explanation. Respond ONLY with the final English sentence.\n\n"
                f"ASL Glosses: {' '.join(tokens)}"
            )
            
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "top_p": 0.9,
                    "stop": ["\n"]
                }
            }
            
            try:
                resp = requests.post(
                    f"{self.url}/api/generate",
                    json=payload,
                    timeout=self.timeout
                )
                if resp.status_code == 200:
                    result = resp.json()
                    callback(result.get("response", "").strip())
                else:
                    logger.error(f"Ollama error {resp.status_code}: {resp.text}")
                    callback(" ".join(tokens).capitalize() + ".")
            except Exception as e:
                logger.error(f"Ollama translation failed: {e}")
                callback(" ".join(tokens).capitalize() + ".")
            finally:
                self.is_translating = False

        import threading
        threading.Thread(target=_run, daemon=True).start()

# Bind real translator to inf
inf.GlossBuffer = MockGlossBuffer
inf.SentenceBoundaryDetector = MockSentenceBoundaryDetector
inf.OllamaTranslator = OllamaTranslator

logger = logging.getLogger("asl_api")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ═════════════════════════════════════════════════════════════════════
# WEBRTC GLOBAL STATE
# ═════════════════════════════════════════════════════════════════════
class WebRTCFrameBuffer:
    def __init__(self):
        self._frame = None
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self.W = 640
        self.H = 480

    def update(self, frame):
        with self._lock:
            self._frame = frame
            self.H, self.W = frame.shape[:2]
        self._new_frame_event.set()

    def read(self):
        if self._new_frame_event.wait(timeout=1.0):
            with self._lock:
                f = self._frame.copy() if self._frame is not None else None
            self._new_frame_event.clear()
            return f
        return None

    def release(self):
        pass

active_webrtc_camera = None
pcs = set()

class OfferRequest(BaseModel):
    sdp: str
    type: str

# ═════════════════════════════════════════════════════════════════════
# REQUEST / RESPONSE MODELS
# ═════════════════════════════════════════════════════════════════════
class StartRequest(BaseModel):
    checkpoint: Optional[str] = None
    camera_id: Optional[str] = None
    conf_threshold: Optional[float] = None
    ollama_model: Optional[str] = None
    disable_translation: Optional[bool] = None


class ThresholdRequest(BaseModel):
    value: float


# ═════════════════════════════════════════════════════════════════════
# SSE EVENT BUS — bridges inference thread → async FastAPI
# ═════════════════════════════════════════════════════════════════════
class EventBus:
    """
    Thread-safe pub/sub for Server-Sent Events.

    The inference thread calls `publish(event_type, data)`.
    Each connected SSE client gets its own queue.Queue and
    receives events as they arrive.
    """

    def __init__(self, maxsize: int = 100):
        self._lock = threading.Lock()
        self._subscribers: Set[queue.Queue] = set()
        self._maxsize = maxsize
        self._recent: deque = deque(maxlen=20)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=self._maxsize)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue):
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, event_type: str, data: dict):
        """Called from ANY thread. Thread-safe."""
        event = {
            "event": event_type,
            "data": data,
            "timestamp": datetime.now().isoformat(),
        }
        with self._lock:
            self._recent.append(event)
            dead = []
            for q in self._subscribers:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.discard(q)

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)


# ═════════════════════════════════════════════════════════════════════
# INFERENCE PIPELINE — runs in a background thread
# ═════════════════════════════════════════════════════════════════════
class InferencePipeline:
    """
    Wraps the full inference stack from new_Inference.py.

    Website edition: continuous auto-accept/reject flow.
    No review mode, no data collection, no pausing.

    RESTART-SAFE with MODEL CACHING:
        - Model + RTMW are loaded once and cached across restarts.
        - stop() releases camera + pipeline state but KEEPS GPU models.
        - start() reuses cached models, only reinitializes camera + state.
        - Full GPU release only happens via release_gpu() or server shutdown.
    """

    def __init__(self, event_bus: EventBus):
        self._bus = event_bus
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # ── GPU-resident models (CACHED across restarts) ────────
        # These are expensive to load (~10s) and are ONLY released
        # on server shutdown via release_gpu(), never on stop().
        self._model = None
        self._label2idx: Dict[str, int] = {}
        self._idx2label: Dict[int, str] = {}
        self._cfg: Dict[str, Any] = {}
        self._device = None
        self._wholebody = None
        self._gpu_initialized: bool = False  # True after first successful load

        # ── Per-run components (recreated on each start) ────────
        self._camera: Optional[inf.CameraThread] = None
        self._tracker: Optional[inf.PersonTracker] = None
        self._feature_ext: Optional[inf.FrameFeatureExtractor] = None
        self._spotter: Optional[inf.SignSpotter] = None
        self._gloss_buf: Optional[inf.GlossBuffer] = None
        self._sentence_det: Optional[inf.SentenceBoundaryDetector] = None
        self._translator: Optional[inf.OllamaTranslator] = None

        # ── State ───────────────────────────────────────────────
        self._conf_threshold: float = 0.25
        self._latest_frame: Optional[bytes] = None  # JPEG bytes
        self._frame_lock = threading.Lock()

        self._current_feat = None
        self._confirmed_label: Optional[str] = None
        self._confirmed_conf: float = 0.0
        self._raw_label: Optional[str] = None
        self._raw_conf: float = 0.0
        self._raw_top5: List = []
        self._history: List[str] = []
        self._segment_count: int = 0
        self._fps: float = 0.0

        # Pending manual sign action (from API)
        self._pending_manual_toggle = False

        # Init handshake (inference thread signals when GPU init is done)
        self._init_config: Dict[str, Any] = {}
        self._init_error: Optional[str] = None
        self._init_done = threading.Event()

    # ── Properties ──────────────────────────────────────────────
    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_truly_running(self) -> bool:
        """Check both flag AND thread liveness — prevents race conditions."""
        return (
            self._running
            and self._thread is not None
            and self._thread.is_alive()
        )

    @property
    def latest_frame_jpeg(self) -> Optional[bytes]:
        with self._frame_lock:
            return self._latest_frame

    @property
    def gpu_cached(self) -> bool:
        """True if model + RTMW are loaded and ready for instant restart."""
        return self._gpu_initialized

    # ── Start ───────────────────────────────────────────────────
    def start(
        self,
        checkpoint: str,
        camera_id="webrtc",
        conf_threshold: float = 0.25,
        rtmw_mode: str = "performance",
        rtmw_backend: str = "onnxruntime",
        rtmw_device: str = "cuda",
        ollama_url: str = inf.DEFAULT_OLLAMA_URL,
        ollama_model: str = inf.DEFAULT_OLLAMA_MODEL,
        ollama_timeout: float = 15.0,
        disable_translation: bool = False,
        sentence_rest_frames: int = inf.SENTENCE_REST_FRAMES,
    ):
        # ── Fix 2 & 4: Force-stop any lingering previous run ───
        # Handles race conditions where _running is False but the
        # old thread hasn't fully exited yet, or camera is still held.
        if self._thread is not None and self._thread.is_alive():
            logger.warning(
                "Old inference thread still alive — forcing stop first"
            )
            self.stop()
        elif self._running:
            logger.warning("_running flag was stale True — forcing stop")
            self.stop()
        elif self._camera is not None:
            logger.warning("Camera was still held — cleaning up")
            self._cleanup_pipeline()

        self._conf_threshold = conf_threshold

        # Store config for the inference thread
        self._init_config = {
            "checkpoint": checkpoint,
            "camera_id": camera_id,
            "rtmw_mode": rtmw_mode,
            "rtmw_backend": rtmw_backend,
            "rtmw_device": rtmw_device,
            "ollama_url": ollama_url,
            "ollama_model": ollama_model,
            "ollama_timeout": ollama_timeout,
            "disable_translation": disable_translation,
            "sentence_rest_frames": sentence_rest_frames,
        }

        # ── Create FRESH instances of ALL pipeline components ───
        # Every per-run component is brand new — no stale state.
        logger.info(f"Opening camera {camera_id}...")
        try:
            if str(camera_id).startswith("webrtc"):
                global active_webrtc_camera
                if active_webrtc_camera is None:
                    active_webrtc_camera = WebRTCFrameBuffer()
                self._camera = active_webrtc_camera
            else:
                self._camera = inf.CameraThread(int(camera_id))
        except Exception as e:
            logger.error(f"Failed to open camera {camera_id}: {e}")
            raise RuntimeError(f"Camera {camera_id} failed: {e}")

        logger.info(
            f"Camera opened: {self._camera.W}x{self._camera.H}"
        )

        self._tracker = inf.PersonTracker()
        self._feature_ext = inf.FrameFeatureExtractor()
        self._spotter = inf.SignSpotter(
            start_threshold=0.008,
            stop_threshold=0.003,
            max_sign_frames=70,
        )
        self._gloss_buf = inf.GlossBuffer()
        self._sentence_det = inf.SentenceBoundaryDetector(
            rest_frames_threshold=sentence_rest_frames,
            min_signs=inf.SENTENCE_MIN_SIGNS,
        )
        self._translator = inf.OllamaTranslator(
            url=ollama_url,
            model=ollama_model,
            timeout=ollama_timeout,
        )

        # Check Ollama (CPU-only networking, safe from main thread)
        if not disable_translation:
            logger.info("Checking Ollama connection...")
            self._translator.check_availability()
            if self._translator.is_available:
                logger.info(f"Ollama ready: {ollama_model}")
            else:
                logger.warning(
                    "Ollama not available — translation disabled"
                )
        else:
            logger.info("Translation disabled by config")

        # ── Reset ALL mutable state ─────────────────────────────
        self._history.clear()
        self._confirmed_label = None
        self._confirmed_conf = 0.0
        self._raw_label = None
        self._raw_conf = 0.0
        self._raw_top5 = []
        self._segment_count = 0
        self._current_feat = None
        self._fps = 0.0
        self._pending_manual_toggle = False
        with self._frame_lock:
            self._latest_frame = None

        # ── Launch background thread ────────────────────────────
        self._init_error = None
        self._init_done = threading.Event()
        self._running = True
        self._thread = threading.Thread(
            target=self._inference_loop, daemon=True, name="inference"
        )
        self._thread.start()

        # Wait for GPU init (up to 60s for first load, fast if cached)
        timeout = 10 if self._gpu_initialized else 60
        logger.info(
            f"Waiting for inference thread init "
            f"(cached={self._gpu_initialized}, timeout={timeout}s)..."
        )
        if not self._init_done.wait(timeout=timeout):
            self._running = False
            self._cleanup_pipeline()
            raise RuntimeError(
                "Inference thread timed out during initialization"
            )

        if self._init_error:
            self._running = False
            self._cleanup_pipeline()
            raise RuntimeError(
                f"Inference thread init failed: {self._init_error}"
            )

        self._bus.publish("pipeline_started", {
            "classes": len(self._label2idx),
            "model_config": {
                "d_model": self._cfg.get("d_model"),
                "num_layers": self._cfg.get("num_layers"),
                "use_gcn": self._cfg.get("use_gcn", False),
            },
            "camera": {
                "width": self._camera.W if self._camera else 0,
                "height": self._camera.H if self._camera else 0,
            },
            "ollama_available": (
                self._translator.is_available
                if self._translator
                else False
            ),
            "conf_threshold": self._conf_threshold,
            "gpu_cached": self._gpu_initialized,
        })
        logger.info("Pipeline started successfully")

    # ── Stop ────────────────────────────────────────────────────
    def stop(self):
        """
        Stop the pipeline. Releases camera + state but KEEPS model cached.

        After stop() returns, start() can reinitialize instantly because
        the model and RTMW are still in GPU memory.
        """
        if not self._running and self._thread is None:
            return

        logger.info("Stopping pipeline...")

        # 1) Signal the inference loop to exit
        self._running = False

        # 2) Wait for inference thread to fully exit BEFORE touching
        #    any shared resources. This prevents the race condition
        #    where the thread is still reading the camera while we
        #    try to release it.
        if self._thread is not None:
            logger.info("Waiting for inference thread to exit...")
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                logger.warning(
                    "Inference thread did not exit after 5s — "
                    "waiting 5 more..."
                )
                self._thread.join(timeout=5)
                if self._thread.is_alive():
                    logger.error(
                        "Inference thread STILL alive after 10s! "
                        "Proceeding with cleanup anyway."
                    )
            else:
                logger.info("Inference thread exited cleanly")
            self._thread = None

        # 3) Release camera + pipeline state (NOT model/RTMW)
        self._cleanup_pipeline()

        # 4) Give the OS time to fully release the camera device.
        #    Windows especially needs this — without it, the next
        #    cv2.VideoCapture(0) can fail silently.
        time.sleep(0.5)

        self._bus.publish("pipeline_stopped", {})
        logger.info(
            "Pipeline stopped — camera released, model cached "
            f"(gpu_cached={self._gpu_initialized})"
        )

    def _cleanup_pipeline(self):
        """
        Release per-run resources: camera, pipeline components, state.
        Does NOT release model or RTMW — those stay cached for fast restart.
        Safe to call multiple times.
        """
        # Camera — must be released cleanly for restart
        if self._camera is not None:
            logger.info("Releasing camera...")
            try:
                self._camera.release()
            except Exception as e:
                logger.warning(f"Camera release error (non-fatal): {e}")
            self._camera = None
            logger.info("Camera released")

        # Per-run components — set to None for fresh creation on next start
        self._tracker = None
        self._feature_ext = None
        self._spotter = None
        self._gloss_buf = None
        self._sentence_det = None
        self._translator = None

        # Clear frame buffer
        with self._frame_lock:
            self._latest_frame = None

    def release_gpu(self):
        """
        Release GPU models (model + RTMW). Only called on server shutdown.
        After this, the next start() will do a full GPU load (~10s).
        """
        logger.info("Releasing GPU resources...")
        self._model = None
        self._wholebody = None
        self._device = None
        self._label2idx = {}
        self._idx2label = {}
        self._cfg = {}
        self._gpu_initialized = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("GPU resources released")

    # ── Actions (called from API endpoints) ─────────────────────
    def manual_sign_toggle(self):
        """Queue a manual sign toggle (equivalent to pressing [S])."""
        self._pending_manual_toggle = True

    def set_threshold(self, value: float):
        self._conf_threshold = max(0.05, min(0.95, value))
        self._bus.publish("threshold_changed", {
            "value": self._conf_threshold,
        })

    def clear_history(self):
        self._history.clear()
        if self._gloss_buf:
            self._gloss_buf.clear()
        if self._sentence_det:
            self._sentence_det.reset()
        self._bus.publish("history_cleared", {})

    def full_reset(self):
        if self._tracker:
            self._tracker.reset()
        if self._feature_ext:
            self._feature_ext.reset()
        if self._spotter:
            self._spotter.reset()
        self._history.clear()
        self._confirmed_label = None
        self._confirmed_conf = 0.0
        self._raw_label = None
        self._raw_conf = 0.0
        self._raw_top5 = []
        self._current_feat = None
        self._segment_count = 0
        if self._gloss_buf:
            self._gloss_buf.clear()
        if self._sentence_det:
            self._sentence_det.reset()
        self._bus.publish("full_reset", {})

    # ── Status snapshot ─────────────────────────────────────────
    def get_status(self) -> dict:
        spotter_state = (
            self._spotter.state if self._spotter else "stopped"
        )
        return {
            "running": self._running,
            "state": spotter_state,
            "fps": round(self._fps, 1),
            "segment_count": self._segment_count,
            "conf_threshold": self._conf_threshold,
            "confirmed_label": self._confirmed_label,
            "confirmed_confidence": round(self._confirmed_conf, 4),
            "raw_label": self._raw_label,
            "raw_confidence": round(self._raw_conf, 4),
            "raw_top5": [
                {"label": l, "confidence": round(c, 4)}
                for l, c in self._raw_top5
            ],
            "history": list(self._history[-20:]),
            "gloss_buffer": (
                self._gloss_buf.current_gloss
                if self._gloss_buf
                else []
            ),
            "gloss_str": (
                self._gloss_buf.current_gloss_str
                if self._gloss_buf
                else ""
            ),
            "translations": (
                self._gloss_buf.translations[-5:]
                if self._gloss_buf
                else []
            ),
            "last_translation": (
                self._gloss_buf.last_translation
                if self._gloss_buf
                else None
            ),
            "ollama_available": (
                self._translator.is_available
                if self._translator
                else False
            ),
            "ollama_translating": (
                self._translator.is_translating
                if self._translator
                else False
            ),
            "gpu_cached": self._gpu_initialized,
            "motion": round(
                self._spotter.current_motion
                if self._spotter
                else 0.0,
                6,
            ),
            "hands_raised": (
                self._spotter.dbg_hands_raised
                if self._spotter
                else False
            ),
            "hands_visible": (
                self._spotter.dbg_hands_visible
                if self._spotter
                else False
            ),
            "buffer_frames": (
                self._spotter.buffer_len if self._spotter else 0
            ),
        }

    # ── Internal: classification (auto-accept / auto-reject) ────
    def _do_classify(self, seg):
        """
        Run classification on a keypoint segment.
        Auto-accepts above threshold, auto-rejects below.
        No review mode — never pauses.
        """
        mf = int(self._cfg.get("max_frames", 128))
        nc = len(self._label2idx)
        vnc = int(self._cfg.get("val_num_clips", 3))
        vmc = int(self._cfg.get("val_max_frames_cap", 384))

        self._segment_count += 1
        sf = seg.shape[0]
        logger.info(f"Segment #{self._segment_count}: {sf} frames")

        probs = inf.classify_segment(
            self._model, seg, mf, self._device, nc, vmc, vnc
        )
        tc, ti = probs.max(0)
        self._raw_conf = float(tc.item())
        self._raw_label = self._idx2label.get(int(ti.item()), "???")

        k = min(5, nc)
        tv, tii = probs.topk(k)
        self._raw_top5 = [
            (self._idx2label.get(int(i.item()), "?"), float(v.item()))
            for v, i in zip(tv, tii)
        ]

        # Always publish detection (regardless of threshold)
        self._bus.publish("sign_detected", {
            "label": self._raw_label,
            "confidence": round(self._raw_conf, 4),
            "top5": [
                {"label": l, "confidence": round(c, 4)}
                for l, c in self._raw_top5
            ],
            "frames": sf,
            "segment": self._segment_count,
        })

        if self._raw_conf >= self._conf_threshold:
            # ── Auto-accept ──
            self._confirmed_label = self._raw_label
            self._confirmed_conf = self._raw_conf
            if (
                not self._history
                or self._history[-1] != self._confirmed_label
            ):
                self._history.append(self._confirmed_label)

            logger.info(
                f"  ACCEPTED: {self._confirmed_label} "
                f"({self._confirmed_conf * 100:.1f}%)"
            )

            # Add to gloss buffer for sentence assembly
            added = self._gloss_buf.add(
                self._confirmed_label, self._confirmed_conf
            )
            if added:
                self._sentence_det.notify_sign_added()
                self._bus.publish("gloss_updated", {
                    "tokens": self._gloss_buf.current_gloss,
                    "gloss_str": self._gloss_buf.current_gloss_str,
                    "latest_sign": self._confirmed_label,
                })

            self._bus.publish("sign_accepted", {
                "label": self._confirmed_label,
                "confidence": round(self._confirmed_conf, 4),
            })
        else:
            # ── Auto-reject ──
            logger.info(
                f"  REJECTED: {self._raw_label} "
                f"({self._raw_conf * 100:.1f}%) "
                f"< {self._conf_threshold * 100:.0f}%"
            )
            self._bus.publish("sign_rejected", {
                "label": self._raw_label,
                "confidence": round(self._raw_conf, 4),
                "threshold": self._conf_threshold,
            })

    # ── Translation callback ────────────────────────────────────
    def _on_translation_done(self, english: str):
        """Called from Ollama translator's background thread."""
        if self._gloss_buf:
            self._gloss_buf.add_translation(english)
        self._bus.publish("translation", {
            "english": english,
            "all_translations": (
                self._gloss_buf.translations[-5:]
                if self._gloss_buf
                else []
            ),
        })
        logger.info(f'  Translation: "{english}"')

    # ── Annotate frame for MJPEG ────────────────────────────────
    def _annotate_frame(self, frame, feat):
        """Draw skeleton overlay and minimal status on the frame."""
        disp = frame.copy()
        H, W = disp.shape[:2]

        if feat is not None:
            inf.draw_skel(
                disp, feat, W, H,
                inf.HAND_L, (200, 255, 100), (150, 200, 80),
            )
            inf.draw_skel(
                disp, feat, W, H,
                inf.HAND_R, (100, 200, 255), (80, 160, 200),
            )
            for idx, col in [
                (inf.WRIST_L, (50, 255, 50)),
                (inf.WRIST_R, (255, 100, 50)),
            ]:
                if feat[idx, 2] >= inf.CONF_THRESH:
                    cx = int(feat[idx, 0] * W)
                    cy = int(feat[idx, 1] * H)
                    cv2.circle(disp, (cx, cy), 6, col, 2, cv2.LINE_AA)

        # State indicator border
        state = self._spotter.state if self._spotter else "idle"
        if state == "signing":
            cv2.rectangle(
                disp, (0, 0), (W - 1, H - 1), (0, 200, 255), 3
            )
        elif state == "manual":
            cv2.rectangle(
                disp, (0, 0), (W - 1, H - 1), (200, 50, 200), 4
            )

        # Minimal top-left status bar
        bar_h = 36
        overlay = disp[0:bar_h, :].copy()
        cv2.addWeighted(
            np.full_like(overlay, (35, 35, 40), np.uint8),
            0.75, overlay, 0.25, 0, overlay,
        )
        disp[0:bar_h, :] = overlay

        sc = {
            "idle": (130, 130, 130),
            "signing": (50, 210, 245),
            "cooldown": (220, 195, 50),
            "manual": (200, 50, 200),
        }.get(state, (130, 130, 130))
        cv2.putText(
            disp,
            f"{state.upper()} | {self._fps:.0f} FPS | "
            f"#{self._segment_count}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, sc, 1, cv2.LINE_AA,
        )

        # Confirmed sign overlay (bottom-right)
        if self._confirmed_label:
            label_text = self._confirmed_label.upper()
            text_size = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
            )[0]
            tx = W - text_size[0] - 20
            ty = H - 20
            cv2.rectangle(
                disp,
                (tx - 10, ty - text_size[1] - 10),
                (W - 6, ty + 10),
                (50, 40, 30), -1,
            )
            cv2.putText(
                disp, label_text, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 160, 50), 2,
                cv2.LINE_AA,
            )

        return disp

    # ── Main inference loop (runs in background thread) ─────────
    def _inference_loop(self):
        """
        Core loop: capture → detect → classify → translate.

        GPU CACHING: If self._gpu_initialized is True, skips the
        expensive model + RTMW loading and reuses what's already
        in memory. Only the camera and pipeline state are new.
        """
        logger.info("Inference thread started")
        print(
            f"[INFERENCE THREAD] Started "
            f"(gpu_cached={self._gpu_initialized})",
            flush=True,
        )

        # ── Phase 1: GPU initialization ─────────────────────────
        # Only load model + RTMW if not already cached from a previous run.
        try:
            cfg = self._init_config

            if not self._gpu_initialized:
                # ── FIRST START: Full GPU init (~10s) ───────────
                logger.info("First start — loading model + RTMW...")
                print(
                    "[INFERENCE THREAD] First start — full GPU init...",
                    flush=True,
                )

                device_str = (
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
                self._device = torch.device(device_str)
                logger.info(f"Device: {self._device}")

                if self._device.type == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True

                # Load model checkpoint
                checkpoint = cfg["checkpoint"]
                if not os.path.isfile(checkpoint):
                    raise FileNotFoundError(
                        f"Checkpoint not found: {checkpoint}. "
                        "Place best_model.pt there, pass --checkpoint <path>, "
                        "or set CHECKPOINT_PATH."
                    )
                logger.info(f"Loading checkpoint: {checkpoint}")
                print(
                    f"[INFERENCE THREAD] Loading: {checkpoint}",
                    flush=True,
                )
                self._model, self._label2idx, self._cfg = inf.load_ckpt(
                    checkpoint, self._device
                )
                self._idx2label = {
                    v: k for k, v in self._label2idx.items()
                }
                mf = int(self._cfg.get("max_frames", 128))
                logger.info(
                    f"Model loaded: {len(self._label2idx)} classes"
                )

                # GPU warmup
                if self._device.type == "cuda":
                    logger.info("GPU warmup (3 forward passes)...")
                    d = torch.randn(
                        1, mf, inf.FLAT_DIM, device=self._device
                    )
                    m = torch.ones(
                        1, mf, dtype=torch.bool, device=self._device
                    )
                    with torch.no_grad(), torch.amp.autocast("cuda"):
                        for _ in range(3):
                            self._model(d, m)
                    del d, m
                    torch.cuda.empty_cache()
                    logger.info("GPU warmup complete")

                # Initialize RTMW on this thread (ONNX Runtime CUDA)
                logger.info("Initializing RTMW wholebody detector...")
                print(
                    "[INFERENCE THREAD] Loading RTMW (ONNX)...",
                    flush=True,
                )
                from rtmlib import Wholebody

                rtmw_device = cfg["rtmw_device"]
                if rtmw_device == "cuda" and not _has_ort_cuda():
                    logger.warning(
                        "ONNX Runtime CUDAExecutionProvider not available — falling back RTMW to CPU"
                    )
                    rtmw_device = "cpu"

                self._wholebody = Wholebody(
                    mode=cfg["rtmw_mode"],
                    backend=cfg["rtmw_backend"],
                    device=rtmw_device,
                )
                logger.info("RTMW ready")

                # Test inference
                logger.info("Testing RTMW with dummy frame...")
                test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                _test_kp, _test_sc = self._wholebody(test_frame)
                logger.info(
                    f"RTMW test OK (kp type: {type(_test_kp)})"
                )
                del test_frame, _test_kp, _test_sc

                # Mark GPU as cached for future restarts
                self._gpu_initialized = True
                logger.info("GPU init complete — models now cached")
                print(
                    "[INFERENCE THREAD] GPU init done — cached for "
                    "future restarts",
                    flush=True,
                )

            else:
                # ── RESTART: Reuse cached models (instant) ──────
                logger.info(
                    "Restart — reusing cached model + RTMW "
                    f"({len(self._label2idx)} classes)"
                )
                print(
                    "[INFERENCE THREAD] Using cached GPU models "
                    "(instant restart)",
                    flush=True,
                )

            # Signal success to start()
            self._init_done.set()

        except Exception as e:
            err_msg = (
                f"GPU init failed: {e}\n{traceback.format_exc()}"
            )
            logger.error(err_msg)
            print(f"[INFERENCE THREAD ERROR] {err_msg}", flush=True)
            self._init_error = str(e)
            self._init_done.set()  # Unblock start()
            self._running = False
            return

        # ── Phase 2: Main frame loop ────────────────────────────
        fpsd = deque(maxlen=30)
        prev_state = "idle"
        consecutive_errors = 0
        consecutive_none_frames = 0
        MAX_CONSECUTIVE_ERRORS = 50
        MAX_NONE_FRAMES = 150  # ~5s at 30fps before giving up

        logger.info(
            f"Entering main frame loop "
            f"(self._running={self._running}, "
            f"camera={self._camera is not None})"
        )

        # Verify camera is alive before entering loop
        if self._camera is None:
            logger.error("Camera is None — cannot enter frame loop!")
            self._running = False
            return

        loop_iteration = 0

        while self._running:
            try:
                t0 = time.perf_counter()
                loop_iteration += 1

                # ── Grab frame ──
                frame = self._camera.read() if self._camera else None
                if frame is None:
                    consecutive_none_frames += 1
                    # Fix 3: Log exactly why we might exit
                    if consecutive_none_frames == 1:
                        logger.warning(
                            "Camera returned None frame "
                            f"(iteration {loop_iteration})"
                        )
                    elif consecutive_none_frames % 30 == 0:
                        logger.warning(
                            f"Camera: {consecutive_none_frames} "
                            f"consecutive None frames "
                            f"(camera obj: {self._camera is not None})"
                        )
                    if consecutive_none_frames >= MAX_NONE_FRAMES:
                        logger.error(
                            f"Camera produced {MAX_NONE_FRAMES} "
                            "consecutive None frames — camera is "
                            "dead. Exiting loop."
                        )
                        self._bus.publish("error", {
                            "message": (
                                "Camera stopped producing frames"
                            ),
                        })
                        break
                    time.sleep(0.01)
                    continue

                # Got a valid frame — reset None counter
                consecutive_none_frames = 0

                H, W = frame.shape[:2]
                feat = None

                # ── Pose estimation ──
                try:
                    kp, sc = self._wholebody(frame)
                except Exception as e:
                    logger.error(f"RTMW inference failed: {e}")
                    print(f"[RTMW ERROR] {e}", flush=True)
                    logger.error(traceback.format_exc())
                    consecutive_errors += 1
                    if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                        logger.error(
                            f"Too many RTMW errors "
                            f"({consecutive_errors}), stopping"
                        )
                        break
                    time.sleep(0.01)
                    continue

                pk, ps = self._tracker.select(kp, sc)
                feat = self._feature_ext.process(pk, ps, W, H)
                self._current_feat = feat

                # ── Sign spotting (auto-detect) ──
                result = self._spotter.update(feat)
                if result is not None:
                    seg, _ = result
                    try:
                        self._do_classify(seg)
                    except Exception as e:
                        logger.error(f"Classification failed: {e}")
                        logger.error(traceback.format_exc())
                        print(
                            f"[CLASSIFY ERROR] {e}", flush=True
                        )

                # ── Manual sign toggle (from API) ──
                if self._pending_manual_toggle:
                    self._pending_manual_toggle = False
                    manual_seg = self._spotter.manual_toggle()
                    if manual_seg is not None:
                        try:
                            self._do_classify(manual_seg)
                        except Exception as e:
                            logger.error(
                                f"Manual classify failed: {e}"
                            )
                            logger.error(traceback.format_exc())
                    else:
                        cur = self._spotter.state
                        self._bus.publish(
                            "state_change", {"state": cur}
                        )

                # ── State change events ──
                cur_state = self._spotter.state
                if cur_state != prev_state:
                    self._bus.publish("state_change", {
                        "state": cur_state,
                        "prev_state": prev_state,
                        "motion": round(
                            self._spotter.current_motion, 6
                        ),
                        "buffer_frames": self._spotter.buffer_len,
                    })
                    prev_state = cur_state

                # ── Sentence boundary detection ──
                if (
                    self._gloss_buf
                    and self._gloss_buf.is_active
                ):
                    boundary = self._sentence_det.update(
                        hands_raised=(
                            self._spotter.dbg_hands_raised
                        ),
                        motion=self._spotter.current_motion,
                        gloss_size=self._gloss_buf.size,
                    )
                    if boundary:
                        tokens = self._gloss_buf.flush()
                        if tokens:
                            gloss_str = " ".join(tokens)
                            logger.info(
                                f"Sentence boundary! "
                                f'Gloss: "{gloss_str}"'
                            )
                            self._bus.publish(
                                "sentence_boundary", {
                                    "gloss_tokens": tokens,
                                    "gloss_str": gloss_str,
                                },
                            )
                            self._translator.translate_async(
                                tokens,
                                callback=(
                                    self._on_translation_done
                                ),
                            )
                            self._sentence_det.reset()

                # ── Annotate frame and encode JPEG ──
                try:
                    annotated = self._annotate_frame(frame, feat)
                    ok, jpeg = cv2.imencode(
                        ".jpg", annotated,
                        [cv2.IMWRITE_JPEG_QUALITY, 75],
                    )
                    if ok:
                        with self._frame_lock:
                            self._latest_frame = jpeg.tobytes()
                except Exception as e:
                    logger.error(
                        f"Frame annotation/encode failed: {e}"
                    )

                # ── FPS tracking ──
                dt = time.perf_counter() - t0
                fpsd.append(1.0 / max(dt, 1e-6))
                self._fps = (
                    float(np.mean(fpsd)) if fpsd else 0.0
                )

                # Reset error counter on successful frame
                consecutive_errors = 0

            except Exception as e:
                consecutive_errors += 1
                logger.error(
                    f"Frame error "
                    f"({consecutive_errors}/"
                    f"{MAX_CONSECUTIVE_ERRORS}): {e}"
                )
                logger.error(traceback.format_exc())
                print(
                    f"[FRAME ERROR {consecutive_errors}] {e}\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    logger.error(
                        "Too many errors — stopping loop"
                    )
                    self._bus.publish("error", {
                        "message": (
                            f"Loop stopped after "
                            f"{consecutive_errors} errors: {e}"
                        ),
                    })
                    break
                time.sleep(0.01)

        # ── Fix 3: Log exact exit reason ────────────────────────
        logger.info(
            f"Inference loop exited: "
            f"_running={self._running}, "
            f"iterations={loop_iteration}, "
            f"none_frames={consecutive_none_frames}, "
            f"errors={consecutive_errors}"
        )
        self._running = False
        print("[INFERENCE THREAD] Loop ended", flush=True)


# ═════════════════════════════════════════════════════════════════════
# GLOBAL STATE
# ═════════════════════════════════════════════════════════════════════
event_bus = EventBus()
pipeline = InferencePipeline(event_bus)

def _has_ort_cuda() -> bool:
    try:
        import onnxruntime as ort
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


# Default config — can be overridden via CLI args or /start request
_HAS_ORT_CUDA = _has_ort_cuda()
_default_config = {
    "checkpoint": os.getenv("CHECKPOINT_PATH", str(inf.DEFAULT_CHECKPOINT)),
    "camera_id": "webrtc",
    "conf_threshold": 0.25,
    "rtmw_mode": os.getenv("RTMW_MODE", "performance" if _HAS_ORT_CUDA else "balanced"),
    "rtmw_backend": "onnxruntime",
    "rtmw_device": os.getenv("RTMW_DEVICE", "cuda" if _HAS_ORT_CUDA else "cpu"),
    "ollama_url": str(inf.DEFAULT_OLLAMA_URL),
    "ollama_model": str(inf.DEFAULT_OLLAMA_MODEL),
    "ollama_timeout": 15.0,
    "disable_translation": False,
    "sentence_rest_frames": inf.SENTENCE_REST_FRAMES,
}


# ═════════════════════════════════════════════════════════════════════
# FASTAPI APP
# ═════════════════════════════════════════════════════════════════════
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Cleanup on shutdown — releases GPU models."""
    yield
    pipeline.stop()
    pipeline.release_gpu()


app = FastAPI(
    title="ASL Real-Time Translation API",
    version="3.1",
    description=(
        "FastAPI wrapper for ASL sign language recognition and "
        "translation. Website edition — continuous flow, "
        "restart-safe with model caching."
    ),
    lifespan=lifespan,
)

# --- CORS Configuration ---
# allow_origins MUST be explicit when allow_credentials=True.
# regex is a fallback for dynamic ngrok URLs.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://[::1]:5500",
        "https://anomalously-unbrothered-tyron.ngrok-free.dev",
    ],
    allow_origin_regex="https?://.*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*", "ngrok-skip-browser-warning", "Authorization"],
    expose_headers=["*"],
)

@app.get("/health")
async def health():
    """Satisfy health checks from some clients."""
    return {
        "status": "ok",
        "running": pipeline.is_running,
        "gpu_cached": pipeline.gpu_cached,
        "mode": "asl_translation",
    }


# ─────────────────────────────────────────────────────────────────────
# POST /offer — WebRTC signaling endpoint
# ─────────────────────────────────────────────────────────────────────
@app.post("/offer")
async def offer(params: OfferRequest):
    offer = RTCSessionDescription(sdp=params.sdp, type=params.type)
    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info(f"WebRTC Connection state is {pc.connectionState}")
        if pc.connectionState == "failed" or pc.connectionState == "closed":
            pcs.discard(pc)

    @pc.on("track")
    def on_track(track):
        logger.info(f"WebRTC Track received: {track.kind}")
        if track.kind == "video":
            global active_webrtc_camera
            if active_webrtc_camera is None:
                active_webrtc_camera = WebRTCFrameBuffer()

            async def consume_track():
                while True:
                    try:
                        frame = await track.recv()
                        img = frame.to_ndarray(format="bgr24")
                        active_webrtc_camera.update(img)
                    except Exception as e:
                        logger.info(f"WebRTC Track ended: {e}")
                        break
            
            asyncio.create_task(consume_track())

    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


# ─────────────────────────────────────────────────────────────────────
# POST /start — launch the inference pipeline
# ─────────────────────────────────────────────────────────────────────
@app.post("/start")
async def start_pipeline(req: StartRequest = StartRequest()):
    # Fix 4: Check BOTH flag AND thread liveness
    if pipeline.is_truly_running:
        return JSONResponse(
            status_code=409,
            content={
                "error": (
                    "Pipeline is already running. "
                    "POST /stop first."
                )
            },
        )

    config = dict(_default_config)
    if req.checkpoint:
        config["checkpoint"] = req.checkpoint
    if req.camera_id is not None:
        config["camera_id"] = req.camera_id
    if req.conf_threshold is not None:
        config["conf_threshold"] = req.conf_threshold
    if req.ollama_model:
        config["ollama_model"] = req.ollama_model
    if req.disable_translation is not None:
        config["disable_translation"] = req.disable_translation

    try:
        pipeline.start(
            checkpoint=config["checkpoint"],
            camera_id=config["camera_id"],
            conf_threshold=config["conf_threshold"],
            rtmw_mode=config["rtmw_mode"],
            rtmw_backend=config["rtmw_backend"],
            rtmw_device=config["rtmw_device"],
            ollama_url=config["ollama_url"],
            ollama_model=config["ollama_model"],
            ollama_timeout=config["ollama_timeout"],
            disable_translation=config["disable_translation"],
            sentence_rest_frames=config["sentence_rest_frames"],
        )
        return {
            "status": "started",
            "gpu_cached": pipeline.gpu_cached,
            "config": config,
        }
    except Exception as e:
        logger.error(f"Failed to start pipeline: {e}")
        logger.error(traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"error": str(e)},
        )


# ─────────────────────────────────────────────────────────────────────
# POST /stop — stop the pipeline
# ─────────────────────────────────────────────────────────────────────
@app.post("/stop")
async def stop_pipeline():
    if not pipeline.is_running:
        return JSONResponse(
            status_code=409,
            content={"error": "Pipeline is not running."},
        )
    pipeline.stop()
    return {
        "status": "stopped",
        "gpu_cached": pipeline.gpu_cached,
    }


# ─────────────────────────────────────────────────────────────────────
# GET /status — current state snapshot
# ─────────────────────────────────────────────────────────────────────
@app.get("/status")
async def get_status():
    return pipeline.get_status()


# ─────────────────────────────────────────────────────────────────────
# GET /stream — Server-Sent Events
# ─────────────────────────────────────────────────────────────────────
@app.get("/stream")
async def sse_stream(request: Request):
    """
    Server-Sent Events endpoint.

    Connect with:
        const es = new EventSource("http://localhost:8000/stream");
        es.onmessage = (e) => {
            const data = JSON.parse(e.data);
            console.log(data.event, data.data);
        };

    Event types:
        pipeline_started   — pipeline is ready
        pipeline_stopped   — pipeline was stopped
        state_change       — idle/signing/cooldown/manual
        sign_detected      — segment classified (includes top5)
        sign_accepted      — sign passed confidence threshold
        sign_rejected      — sign below confidence threshold
        gloss_updated      — gloss buffer changed
        sentence_boundary  — sentence detected, sending to Ollama
        translation        — Ollama returned English translation
        threshold_changed  — confidence threshold updated
        history_cleared    — history/translations cleared
        full_reset         — everything was reset
        error              — something went wrong
    """
    q = event_bus.subscribe()

    async def stream_events():
        last_data_time = time.time()
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = q.get_nowait()
                    last_data_time = time.time()
                    e_type = event.get("event", "message")
                    e_data = event.get("data", event)
                    yield f"event: {e_type}\ndata: {json.dumps(e_data)}\n\n"
                except queue.Empty:
                    now = time.time()
                    if now - last_data_time > 15.0:
                        yield ": keepalive\n\n"
                        last_data_time = now
                    await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            pass
        finally:
            event_bus.unsubscribe(q)

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ─────────────────────────────────────────────────────────────────────
# GET /video_feed — MJPEG stream
# ─────────────────────────────────────────────────────────────────────
@app.get("/video_feed")
async def video_feed():
    """
    MJPEG video stream with skeleton overlay.

    Use in HTML:
        <img src="http://localhost:8000/video_feed" />
    """
    async def generate():
        while True:
            jpeg = pipeline.latest_frame_jpeg
            if jpeg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
            await asyncio.sleep(0.033)  # ~30fps cap

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache"},
    )


# ─────────────────────────────────────────────────────────────────────
# POST /manual_sign — toggle manual recording [S]
# ─────────────────────────────────────────────────────────────────────
@app.post("/manual_sign")
async def manual_sign():
    if not pipeline.is_running:
        return JSONResponse(
            status_code=409,
            content={"error": "Pipeline not running"},
        )
    pipeline.manual_sign_toggle()
    return {"status": "toggled"}


# ─────────────────────────────────────────────────────────────────────
# POST /threshold — adjust confidence threshold
# ─────────────────────────────────────────────────────────────────────
@app.post("/threshold")
async def set_threshold(req: ThresholdRequest):
    pipeline.set_threshold(req.value)
    return {
        "status": "updated",
        "value": pipeline._conf_threshold,
    }


# ─────────────────────────────────────────────────────────────────────
# POST /clear — clear translations and history
# ─────────────────────────────────────────────────────────────────────
@app.post("/clear")
async def clear_history():
    pipeline.clear_history()
    return {"status": "cleared"}


# ─────────────────────────────────────────────────────────────────────
# POST /reset — full reset
# ─────────────────────────────────────────────────────────────────────
@app.post("/reset")
async def full_reset():
    pipeline.full_reset()
    return {"status": "reset"}


# ─────────────────────────────────────────────────────────────────────
# GET /api — API info (root / serves the static web UI)
# ─────────────────────────────────────────────────────────────────────
@app.get("/api")
async def api_info():
    return {
        "service": "ASL Real-Time Translation API",
        "version": "3.1",
        "running": pipeline.is_running,
        "gpu_cached": pipeline.gpu_cached,
        "endpoints": {
            "POST /start": "Launch inference pipeline",
            "POST /stop": "Stop pipeline (keeps model cached)",
            "GET /status": "Current state snapshot (JSON)",
            "GET /stream": "Server-Sent Events (real-time)",
            "GET /video_feed": "MJPEG camera stream",
            "POST /offer": "WebRTC signaling endpoint",
            "POST /manual_sign": "Toggle manual recording [S]",
            "POST /threshold": "Set confidence {value: 0.25}",
            "POST /clear": "Clear translations/history [C]",
            "POST /reset": "Full reset [R]",
        },
    }


# ─────────────────────────────────────────────────────────────────────
# WS /ws/stt — STT websocket endpoint
# ─────────────────────────────────────────────────────────────────────
@app.websocket("/ws/stt")
async def ws_stt(websocket: WebSocket):
    """
    STT websocket endpoint. This backend (v3.1) is for ASL.
    It does NOT support Google Cloud STT natively.
    """
    await websocket.accept()
    try:
        await websocket.send_text(json.dumps({
            "type": "status",
            "text": "STT Not Supported (ASL Server Edition)"
        }))
        while True:
            await websocket.receive_text()
    except Exception:
        pass
    finally:
        try: await websocket.close()
        except: pass


# ─────────────────────────────────────────────────────────────────────
# Static Web UI (same-origin serving for desktop, tablet & mobile)
# Mounted last so all API & WebSocket routes take precedence.
# ─────────────────────────────────────────────────────────────────────
_WEB_DIR = Path(__file__).resolve().parents[1] / "web"
if _WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_WEB_DIR), html=True), name="web")


# ═════════════════════════════════════════════════════════════════════
# CLI + MAIN
# ═════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(
        description="ASL Real-Time Translation — FastAPI Server"
    )
    p.add_argument("--host", default="0.0.0.0", help="Bind host")
    p.add_argument(
        "--port", type=int, default=8000, help="Bind port"
    )
    p.add_argument(
        "--checkpoint", default=None,
        help="Override default checkpoint path",
    )
    p.add_argument(
        "--camera", type=str, default="webrtc",
        help="Override camera ID",
    )
    p.add_argument(
        "--conf_threshold", type=float, default=None,
        help="Override confidence threshold",
    )
    p.add_argument(
        "--ollama_url", default=None,
        help="Override Ollama API URL",
    )
    p.add_argument(
        "--ollama_model", default=None,
        help="Override Ollama model name",
    )
    p.add_argument(
        "--disable_translation", action="store_true",
        help="Disable Ollama translation",
    )
    p.add_argument(
        "--rtmw_device", default=None,
        help="Override RTMW device (cuda or cpu)",
    )
    p.add_argument(
        "--rtmw_mode", default=None,
        help="Override RTMW mode (performance, balanced, lightweight)",
    )
    p.add_argument(
        "--auto_start", action="store_true",
        help="Auto-start pipeline on server launch",
    )
    return p.parse_args()


def main():
    import uvicorn

    args = parse_args()

    # Apply CLI overrides to default config
    if args.checkpoint:
        _default_config["checkpoint"] = args.checkpoint
    if args.camera is not None:
        _default_config["camera_id"] = args.camera
    if args.conf_threshold is not None:
        _default_config["conf_threshold"] = args.conf_threshold
    if args.ollama_url:
        _default_config["ollama_url"] = args.ollama_url
    if args.ollama_model:
        _default_config["ollama_model"] = args.ollama_model
    if args.disable_translation:
        _default_config["disable_translation"] = True
    if args.rtmw_device:
        _default_config["rtmw_device"] = args.rtmw_device
    if args.rtmw_mode:
        _default_config["rtmw_mode"] = args.rtmw_mode

    print("\n" + "=" * 66)
    print("  ASL REAL-TIME TRANSLATION — FastAPI Server v3.1")
    print("  Restart-safe with model caching")
    print(f"  http://{args.host}:{args.port}")
    print(f"  Checkpoint: {_default_config['checkpoint']}")
    print(f"  RTMW:       {_default_config['rtmw_device']} ({_default_config['rtmw_mode']})")
    print(f"  Ollama:     {_default_config['ollama_model']}")
    if args.auto_start:
        print("  Auto-start: YES")
    print("=" * 66 + "\n")

    if args.auto_start:
        def _auto_start():
            time.sleep(1.5)  # Wait for uvicorn to be ready
            try:
                pipeline.start(**{
                    k: v for k, v in _default_config.items()
                })
            except Exception as e:
                logger.error(f"Auto-start failed: {e}")

        threading.Thread(
            target=_auto_start, daemon=True
        ).start()

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    main()