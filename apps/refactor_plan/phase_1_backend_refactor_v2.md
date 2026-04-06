# Phase 1 — Backend Refactor and Unification (v2)

This is the highest-priority execution plan.

## Goal

Refactor the current backend into a clean single-backend platform while preserving the working ASL inference behavior.

Do **not** rewrite ASL inference from scratch.
Do **not** keep `web/backend` as an active runtime path.

---

## Current state summary

### Active backend path to preserve
- `backend/api_server.py`
- `backend/webcam_pro_final.py`

### Runtime path to eliminate
- `web/backend/*`

### Practical conclusion
The current codebase has **one real backend worth preserving** and **one prototype backend to archive**.

`web/backend` is not “useful” as a final runtime. It is useful only as a reference source for ideas:
- Google OAuth flow patterns
- separate STT/TTS wrappers
- some provider-specific logic

But it must not remain in the final runtime architecture.

---

## Target backend structure

```text
backend/
  app/
    main.py
    core/
      config.py
      flags.py
      logging.py
      security.py
      dependencies.py
    schemas/
      auth.py
      sessions.py
      asl.py
      voice.py
      common.py
    api/
      routes/
        health.py
        auth.py
        sessions.py
        realtime.py
        settings.py
        legacy_compat.py
    services/
      inference/
        pipeline_runtime.py
        frame_source.py
        event_bus.py
        session_manager.py
      asl/
        provider_base.py
        provider_word_level.py
        provider_seq2seq.py
        provider_seq2seq_stub.py
        boundary/
          motion_boundary.py
          kinematic_boundary.py
        translation/
          sentence_assembler.py
      voice/
        stt_service.py
        tts_service.py
        translation_service.py
      auth/
        supabase_auth.py
      storage/
        user_repo.py
        session_repo.py
    tests/
      test_health.py
      test_flags.py
      test_auth.py
      test_legacy_routes.py
      test_mock_pipeline.py
  api_server.py
  webcam_pro_final.py
  README.md
  .env.example
```

---

## Refactor strategy

### Step 1 — Freeze current behavior
Before moving code:
- capture current route list from `backend/api_server.py`
- capture request/response shapes for:
  - `/start`
  - `/stop`
  - `/status`
  - `/stream`
  - `/video_feed`
  - `/reset`
  - `/clear`
  - `/threshold`
  - `/manual_sign`
  - `/offer` if present/used for WebRTC
- write this into `backend/app/api/legacy_contract.md`

Purpose:
- preserve working frontend compatibility during the refactor

### Step 2 — Create app package and thin entrypoint
- keep `backend/api_server.py` only as a thin compatibility launcher
- move the real FastAPI app into `backend/app/main.py`
- `api_server.py` should import `app.main:create_app` or `app.main:app`

### Step 3 — Split config, flags, and dependency wiring
Create:
- `core/config.py` — typed settings loader
- `core/flags.py` — feature flag helpers
- `core/security.py` — auth/token helpers
- `core/dependencies.py` — shared route dependencies

Do not leave env parsing scattered across the codebase.

### Step 4 — Define feature flags
All backend behavior must be controlled through typed settings.

Required env flags:

```env
APP_ENV=local
LOG_LEVEL=INFO

AUTH_ENABLED=true
AUTH_REQUIRED=true
AUTH_PROVIDER=supabase

SUPABASE_URL=
SUPABASE_ANON_KEY=
SUPABASE_SERVICE_ROLE_KEY=
SUPABASE_JWKS_URL=

ASL_ENABLED=true
ASL_PROVIDER=word_level
ASL_WORD_MODEL_CONFIG=
ASL_WORD_MODEL_CHECKPOINT=
ASL_SEQ2SEQ_MODEL_PATH=
ASL_BOUNDARY_MODE=kinematic

STT_ENABLED=true
STT_PROVIDER=mock
STT_REQUIRE_API_KEY=false
GOOGLE_STT_CREDENTIALS_JSON=

TRANSLATION_ENABLED=true
TRANSLATION_PROVIDER=mock
TRANSLATION_REQUIRE_API_KEY=false
OLLAMA_URL=http://localhost:11434
GEMINI_API_KEY=

TTS_ENABLED=true
TTS_PROVIDER=mock
TTS_REQUIRE_API_KEY=false
GOOGLE_TTS_CREDENTIALS_JSON=

ALLOW_LEGACY_ROUTES=true
ALLOW_DEMO_USER=true
DEMO_USER_ID=local-demo-user
```

Behavior requirements:
- if `AUTH_ENABLED=false` or `AUTH_REQUIRED=false`, backend injects a demo/dev user
- if a provider is disabled or missing keys and `*_REQUIRE_API_KEY=false`, backend falls back to a mock provider
- local testing must work without external keys

### Step 5 — Replace ad hoc auth with Supabase auth architecture
Do not keep the `web/backend/auth_google.py` auth model.

Final auth model:
- mobile and web sign in via Supabase client SDKs
- frontend sends Supabase access token to backend
- backend verifies JWT and derives user context
- backend uses user context for data ownership, saved sessions, and route protection

Reasoning:
- this unifies web and mobile auth
- removes one-off Google cookie/session code
- matches Supabase’s documented support for Expo/React Native and web auth flows, JWT-based session handling, and RLS-backed database access. citeturn113191search2turn113191search3turn113191search1turn113191search5

Implementation detail:
- for browser SSE, do **not** rely on native `EventSource` auth limitations
- the new React web app should use a fetch-based SSE client that can send headers
- mobile already supports headers in its SSE library

### Step 6 — Introduce provider interfaces
Create interfaces for:
- `ASLProvider`
- `STTProvider`
- `TranslationProvider`
- `TTSProvider`

Each provider must support:
- `enabled()`
- `health()`
- `infer()` or provider-equivalent operation
- mock fallback provider if applicable

### Step 7 — Model router for word-level and seq2seq
Create `services/asl/provider_base.py` and implement:
- `WordLevelASLProvider`
- `Seq2SeqASLProvider`
- `Seq2SeqStubProvider`

The runtime must not care which provider is active. It should only consume normalized events.

### Step 8 — Normalize backend events
Define one event schema for both ASL and voice flows:

```json
{
  "type": "caption.partial | caption.final | translation.partial | translation.final | status | error",
  "source": "asl | voice",
  "session_id": "...",
  "text": "...",
  "gloss": "...",
  "meta": {}
}
```

This event schema becomes the shared contract for mobile and web.

### Step 9 — Create route groups
Create routes for:
- `health`
- `auth`
- `sessions`
- `realtime`
- `settings`
- `legacy_compat`

Keep old routes alive during migration if `ALLOW_LEGACY_ROUTES=true`.

### Step 10 — Preserve current ASL pipeline first
Do not re-architect the actual detection/classification path in this phase.

Instead:
- wrap existing pipeline behavior behind `WordLevelASLProvider`
- move only enough code out of `api_server.py` / `webcam_pro_final.py` to make ownership clear

### Step 11 — Create smoke tests
Minimum backend tests:
- app boots with all providers mocked
- app boots with auth disabled
- `/health` returns provider health
- `/start` and `/stop` work in mocked mode
- legacy routes still respond if enabled
- ASL provider selection changes by env

---

## Stop-and-ask conditions

Stop and ask the user before proceeding if:

1. Supabase project values are required and not yet available.
2. Current WebRTC signaling behavior cannot be preserved without frontend changes.
3. `backend/webcam_pro_final.py` contains hidden side effects that make provider extraction unsafe without a live test.
4. There is uncertainty whether voice streaming should be WebRTC-audio or WebSocket-PCM for the shared contract.

If ambiguous, choose the smallest backend-preserving change and ask.

---

## Phase-1 acceptance criteria

This phase is complete only when:

- `web/backend` is no longer required for any active path
- backend can run with `AUTH_REQUIRED=false` and all providers mocked
- backend can run with real ASL provider and mocked voice/translation/TTS
- current mobile ASL path still works against the refactored backend
- route and event contracts are documented
