# Web app (local dev)

## Run (no Google OAuth)

### 1) Backend (FastAPI)

Create a file at `apps/web/backend/.env`:

```env
AUTH_REQUIRED=false
FRONTEND_ORIGIN=http://127.0.0.1:5500
SESSION_SECRET=dev_change_me
ASL_API_ENABLED=true
# Optional overrides:
# ASL_MODEL_CONFIG=../../tools/universal-ml-v4/config/asl_signnet_v16a_ctr_conformer_best.yaml
# ASL_MODEL_CHECKPOINT=../../tools/universal-ml-v4/experiments/2026-03-08/asl_signnet_v16a_ctr_v001/checkpoints/best_val_Accuracy.ckpt
# ASL_GLOSS_VOCAB=../../data/training_ready/asl_citizen_arrow/gloss_vocab.json
```

Start the backend:

```powershell
# from repo root
cd .\Sign2TextAI
.\tools\universal-ml-v4\.venv\Scripts\activate
cd .\apps\web\backend
python -m uvicorn stt_backend:app --host 127.0.0.1 --port 8000 --reload
```

### 2) Frontend (static server)

```powershell
# in a second terminal
cd apps\web
python -m http.server 5500
```

Open:

`http://127.0.0.1:5500/index.html`

### 3) ASL smoketest (optional)

With the backend dependencies installed and venv active:

```powershell
cd .\Sign2TextAI
.\tools\universal-ml-v4\.venv\Scripts\activate
python apps/web/backend/asl_smoke_test.py --image data/5629493048361089-HANDSOME_1.mp4 --video
```

You should see a JSON prediction block where `prediction` is the gloss (e.g. `"HANDSOME"`).

## Run (with Google OAuth)

- Remove `AUTH_REQUIRED=false` (or set it to `true`), then configure
  `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and `GOOGLE_REDIRECT_URIS`
  (or `GOOGLE_REDIRECT_URI`) for the backend.

## ASL API contract (phase 1 REST)

- `GET /api/asl/health`
  - Returns readiness/config info:
  - `enabled`, `ready`, `error`, `checkpointPath`, `configPath`, `vocabPath`, `device`.

- `POST /api/asl/predict` (`multipart/form-data`)
  - Form fields:
    - `file`: image (`image/jpeg`, `image/png`) or short clip (`video/*`)
    - `top_k` (optional, default `5`)
  - Success payload:
    - `prediction`: top gloss string
    - `classId`: top class id
    - `confidence`: top confidence score
    - `topK`: array of `{ classId, gloss, confidence }`
    - `latencyMs`, `modelVersion`, `numFrames`
  - Errors:
    - `400`: empty/invalid media payload
    - `503`: model disabled or failed to load
    - `500`: unexpected inference/runtime failure

## ASL API contract (phase 2 WebSocket)

- `WS /ws/asl`
  - Client messages:
    - `{"type":"config","windowFrames":24,"strideFrames":8,"topK":3}`
    - `{"type":"chunk","image":"<base64 or data-url jpeg>"}` or binary jpeg frame
    - `{"type":"stop"}`
  - Server messages:
    - `{"type":"status", ...}`
    - `{"type":"interim","text":"...","confidence":0.0,"topK":[...],"numFrames":N}`
    - `{"type":"final","text":"...","confidence":0.0,"topK":[...],"numFrames":N}`
    - `{"type":"error","text":"..."}`
