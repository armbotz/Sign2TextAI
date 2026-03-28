# Sign2TextAI - Agent Handoff Summary

## What this project is

`Sign2TextAI` is an ASL-to-English communication system with:

- `apps/web`: browser UI + FastAPI backend for ASL/STT/translate/TTS flows
- `apps/mobile`: React Native app with ASL/STT capture UX
- `tools/universal-ml-v4`: model training/inference code and configs

Current work focuses on serving ASL model inference from checkpoint and wiring it into web/mobile.

---

## Key model artifacts used

- Checkpoint:
  - `tools/universal-ml-v4/experiments/2026-03-08/asl_signnet_v16a_ctr_v001/checkpoints/best_val_Accuracy.ckpt`
- Config:
  - `tools/universal-ml-v4/config/asl_signnet_v16a_ctr_conformer_best.yaml`
- Vocabulary:
  - `data/training_ready/asl_citizen_arrow/gloss_vocab.json`

Important mismatch discovered:
- Config declares 28-channel input.
- Checkpoint weights expect 16-channel input (`0.bn.weight` shape is 16).
- Serving code now auto-adapts to checkpoint channel width and adjusts stream `in_dim`.

---

## Major changes completed in this chat

## 1) OAuth requirement disabled for local usage

Backend (`apps/web/backend/stt_backend.py`):
- Added `AUTH_REQUIRED` env flag (default true).
- Added local dummy-user behavior when `AUTH_REQUIRED=false`.
- Relaxed auth checks for HTTP/WebSocket in local mode.
- `/auth/me` and `/auth/logout` are local-friendly when auth disabled.
- Added clear behavior for `/auth/login` and `/auth/callback` in local mode.

Frontend:
- `apps/web/app.js`: auth gating bypass in local mode.
- `apps/web/index.html`: auth UI/login flow bypass when local auth is disabled.

---

## 2) ASL inference service + API

Added:
- `apps/web/backend/asl_inference.py`

Responsibilities:
- Lazy-load model/config/vocab
- Server-side MediaPipe extraction (86 selected nodes)
- Build 7-channel base features and apply feature blocks
- Run model inference, decode top-k via `gloss_vocab.json`

Endpoints added in `apps/web/backend/stt_backend.py`:
- `GET /api/asl/health`
- `POST /api/asl/predict` (multipart file image/video)
- `POST /api/asl/predict_frames` (JSON array of base64 frames)
- `WS /ws/asl`

Also updated root endpoint metadata and `/health` output to include ASL status fields.

---

## 3) ASL frontend integration and tuning knobs

Web app (`apps/web/app.js` + `apps/web/index.html`):
- Replaced placeholder ASL behavior with real backend calls.
- Added ASL tuning panel for temporary testing:
  - Window length (ms)
  - Step window (ms)
  - Min confidence
- Implemented overlapping time-window behavior:
  - Example: `0-1.0s`, `0.5-1.5s`, `1.0-2.0s`
- Added ASL debug badge showing live stats:
  - sent, completed, dropped, errors, avg latency, frames/window, inflight

Diagnostic behavior and load-shedding:
- Overlapping windows are used via `window_ms` and `step_ms`.
- Frontend now uses adaptive scheduling (dynamic timeout, not fixed flood interval) so step cadence can adjust toward observed latency.
- Frames per inference window are capped/downsampled (`MAX_FRAMES_PER_WINDOW=24`) to control payload size.
- Busy ticks are coalesced (pending-step behavior) to avoid request pileups.
- API errors increment `err` in badge and are shown in status text; 503 triggers temporary backoff.
- This reduces runaway frame drops and helps diagnose CPU bottlenecks.

---

## 4) Mobile ASL integration

Updated:
- `apps/mobile/app/index.tsx`

Changes:
- Replaced mock ASL word generator with backend ASL calls using camera snapshots.
- Uses configurable backend URL:
  - `EXPO_PUBLIC_ASL_BACKEND_URL` (default `http://127.0.0.1:8000`)

---

## 5) Smoke test support

Updated:
- `apps/web/backend/asl_smoke_test.py`

Now supports video testing via:
- `--video` flag, and extension-based content-type handling.

Example:
```powershell
python apps/web/backend/asl_smoke_test.py --image data/5629493048361089-HANDSOME_1.mp4 --video
```

---

## 6) Dependency and docs updates

Updated:
- `apps/web/backend/requirements.txt`
  - added `python-multipart`, `PyYAML`, `torch`
- `apps/web/README.md`
  - run commands for backend/frontend
  - smoke test command with provided mp4
  - API contract notes

---

## Current known caveats

1. ASL model load can still fail if:
- wrong checkpoint/config path
- incompatible checkpoint architecture beyond channel mismatch
- missing runtime deps/GPU constraints

2. `POST /api/asl/predict_frames` previously returned many 503s due to missing `ensure_loaded()`.
- Fixed in backend.
- If 503 persists, inspect response JSON `detail` and `/api/asl/health`.

4. ASL consistency can still vary between smoke test clips and live signing due to:
- webcam framing/lighting differences,
- signer speed not matching `window_ms`/`step_ms`,
- CPU latency vs configured step.

Recommended starting test profile (CPU):
- window: `1200ms`
- step: `900-1200ms`
- min confidence: `0.35` (raise to `0.45` once stable)

3. ASL tuning controls are intentionally temporary test knobs (frontend-side).
- Not hardened as production config UX.

---

## Local run checklist

## Backend `.env` (`apps/web/backend/.env`)
```env
AUTH_REQUIRED=false
FRONTEND_ORIGIN=http://127.0.0.1:5500
ASL_API_ENABLED=true
SESSION_SECRET=dev_change_me
```

## Start backend
```powershell
cd C:\GitStuff\Sign2TextAI
.\.venv\Scripts\activate
cd .\apps\web\backend
uvicorn stt_backend:app --host 127.0.0.1 --port 8000 --reload
```

## Start frontend
```powershell
cd C:\GitStuff\Sign2TextAI\apps\web
python -m http.server 5500
```

Open:
- `http://127.0.0.1:5500/index.html`

Useful health checks:
- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/api/asl/health`

---

## Files most relevant for future agents

- `apps/web/backend/stt_backend.py`
- `apps/web/backend/asl_inference.py`
- `apps/web/backend/asl_smoke_test.py`
- `apps/web/app.js`
- `apps/web/index.html`
- `apps/web/README.md`
- `apps/mobile/app/index.tsx`
- `tools/universal-ml-v4/config/asl_signnet_v16a_ctr_conformer_best.yaml`
- `data/training_ready/asl_citizen_arrow/gloss_vocab.json`

