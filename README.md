# Sign2TextAI — Real-Time ASL Vision & Inference Pipeline

**Sign2TextAI** is a multi-stage computer vision and sequence-translation platform that ingests real-time video streams (30 FPS), extracts 3D anatomical and kinematic landmarks, classifies American Sign Language (ASL) gloss sequences with confidence-gated quality control, and translates raw ASL glosses into fluent English.

The backend is packaged for reproducible, least-privilege Linux deployment using hardened **non-root Docker** containers (`cap_drop: ALL`, `no-new-privileges`) paired with **Chainguard S3-compatible object storage (MinIO)**.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Video Stream (WebRTC / Camera 30 FPS)"] --> B["Person Tracker & Landmark Extractor (MediaPipe / RTMW)"]
    B --> C["Kinematic Sign Spotter & PyTorch / ONNX Classifier"]
    C -->|"Confidence-Gated Gloss Tokens"| D["Gloss Buffer & Boundary Detector"]
    D -->|"OSV / Time-Topic-Comment / NMMs"| E["ASL-Aware Gloss2Text LLM (Ollama / Gemini)"]
    C & E --> F["Thread-Safe SSE Event Bus & REST API (FastAPI)"]
    F --> G["Web & Mobile Clients"]
    F <--> H["S3-Compatible Object Storage (Chainguard MinIO)"]
```

---

## Key Engineering Highlights

- **Low-Latency Vision & Inference Runtime (`apps/backend/api_server.py`):**
  - Dedicated inference worker thread with **GPU model & RTMW caching**, allowing instant pipeline stop/start cycles without reloading model weights.
  - Exposes real-time **Server-Sent Events (`GET /stream`)**, annotated **MJPEG (`GET /video_feed`)**, **WebRTC** frame buffering, and live telemetry/health snapshots (`GET /status`).
- **Linguistically Accurate ASL `Gloss2Text` Translation:**
  - Explicitly models ASL as a distinct visual-spatial language rather than signed English—handling **Time-Topic-Comment** and **Object-Subject-Verb (OSV)** syntax, restoring omitted articles/linking verbs, preserving temporal tense markers, and respecting **Non-Manual Marker (NMM)** tags (`[Q_YN]`, `[Q_WH]`, `[NEG]`).
- **Modular Model-Provider Design (`apps/refactor_plan/`):**
  - Designed around a normalized event contract (`ASLProvider` / `ASLModelRouter`) decoupling client applications from word-level classifiers vs. continuous `seq2seq` models.
- **Zero-Trust Container & Runtime Hardening (`Dockerfile` & `docker-compose.yml`):**
  - Runs strictly as an unprivileged user (`appuser`, `uid=999`) on `python:3.11-slim`.
  - Enforces `cap_drop: ALL` (`CapEff: 0000000000000000`), `no-new-privileges: true`, ephemeral `tmpfs` (`/tmp`), `4g` memory ceilings, and automated `/status` Docker healthchecks.
  - Strict `.dockerignore` excludes `.env` secrets, credentials, virtual environments, and raw training artifacts from the build context.
  - Paired with **Chainguard's distroless MinIO** (`cgr.dev/chainguard/minio`) for local S3-compatible object storage.

---

## Repository Structure

```text
Sign2TextAI/
├── apps/
│   ├── backend/                 # Production FastAPI inference server & hardened Dockerfile
│   │   ├── api_server.py        # REST, SSE EventBus, WebRTC buffer, GPU-cached pipeline
│   │   ├── webcam_pro_final.py  # Person tracker, landmark extractor, kinematic sign spotter
│   │   └── Dockerfile           # Non-root Python 3.11 container definition
│   ├── web/                     # Browser client & auxiliary STT/TTS/translation modules
│   ├── mobile/                  # Expo / React Native mobile client (WebRTC + live captions)
│   └── refactor_plan/           # v2 architecture specs, model-router & environment contracts
├── tools/                       # Model checkpoint loaders & training/evaluation utilities
├── tests/                       # Automated backend & feature-extraction pytest suites
├── docker-compose.yml           # Hardened local dev-to-prod stack (FastAPI + Chainguard MinIO)
└── .dockerignore                # Build-context & secret-isolation rules
```

---

## Quickstart (Docker — Recommended)

### 1. Build & Launch the Hardened Stack
```bash
git clone -b Arman https://github.com/armbotz/Sign2TextAI.git
cd Sign2TextAI

docker compose build
docker compose up -d
```
*(On Debian/Kali systems using standalone Compose, run `docker-compose build && docker-compose up -d`.)*

### 2. Verify Container Health & Security Controls
```bash
# 1. Confirm containers are Up and Healthy
docker ps

# 2. Verify non-root execution (uid=999 appuser)
docker exec sign2text-api id

# 3. Verify all Linux kernel capabilities are dropped (0000000000000000)
docker exec sign2text-api grep CapEff /proc/self/status

# 4. Query FastAPI runtime status
curl -s http://localhost:8000/status
```

- **FastAPI Interactive Docs (Swagger UI):** `http://localhost:8000/docs`
- **MinIO S3 Console (Local Dev):** `http://localhost:9001`

---

## Configuration (Environment Variables)

Key runtime settings (configured via `.env` or `docker-compose.yml` without code edits):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_ENV` | `local` | Runtime environment (`local`, `demo`, `production`) |
| `OLLAMA_URL` | `http://host.docker.internal:11434` | Endpoint for local Ollama `Gloss2Text` LLM service |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Ollama model tag used for ASL gloss-to-English translation |
| `SENTENCE_REST_FRAMES` | `15` | Rest frames before triggering sentence assembly |
| `SENTENCE_MIN_SIGNS` | `2` | Minimum confirmed gloss tokens per translated phrase |
| `S3_ENDPOINT_URL` | `http://minio:9000` | S3-compatible object storage endpoint (MinIO locally / AWS S3 in prod) |

---

## Core API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/status` | JSON snapshot of pipeline health, FPS, active thresholds, and gloss buffer |
| `GET` | `/stream` | Server-Sent Events (SSE) stream for live glosses and translated sentences |
| `GET` | `/video_feed` | Annotated MJPEG stream |
| `POST` | `/start` | Start inference pipeline (reuses cached GPU models on restart) |
| `POST` | `/stop` | Stop camera/stream loop while keeping models cached in memory |
| `POST` | `/threshold` | Dynamically adjust classification confidence threshold (`0.05`–`0.95`) |
| `POST` | `/reset` | Reset trackers, spotter state, and translation history |
