# Antigravity Execution Plan — App/Backend Refactor

This plan is written for direct execution by an implementation agent.

## Objective

Refactor the app repo into a clean, testable, documented structure with:
- **one canonical backend**
- **thin frontend clients**
- **Supabase Auth + database**
- **documented runtime flow**
- **modular backend inference orchestration**

The canonical backend is the current `backend/api_server.py` + `backend/webcam_pro_final.py` path.

Do **not** continue building on `web/backend/` as active runtime code.

---

# Phase 0 — Safety / Constraints

## Hard rules

1. Do **not** delete legacy code immediately. First move it into an `archive/` area.
2. Do **not** change the ASL model behavior during the first refactor pass.
3. Do **not** move inference math or model logic unless required; wrap it first.
4. The frontend must become thinner, not thicker.
5. Backend owns:
   - frame reception
   - buffering
   - preprocessing
   - sign spotting
   - classification
   - translation
   - transcript/session persistence
6. If any step risks breaking the current mobile demo path, stop and ask before changing runtime behavior.

---

# Phase 1 — Repo cleanup and archival

## 1.1 Create archive folders
Create:
```text
archive/
  web_prototype/
  web_prototype_backend/
  mobile_template/
  experiments/
```

## 1.2 Move legacy / dead code
Move these into archive:

### Archive `web/backend/`
Move all of:
- `web/backend/asl_inference.py`
- `web/backend/asl_smoke_test.py`
- `web/backend/auth_google.py`
- `web/backend/stt_backend.py`
- `web/backend/translate.py`
- `web/backend/tts_backend.py`

to:
```text
archive/web_prototype_backend/
```

### Archive likely unused web/mobile files
Move:
- `web/textSource.js`
- Expo template leftovers from `mobile/components/*`, `mobile/components/ui/*`, `mobile/constants/theme.ts`, `mobile/hooks/use-color-scheme*`, `mobile/hooks/use-theme-color.ts`, `mobile/scripts/reset-project.js`

to:
```text
archive/mobile_template/
archive/web_prototype/
```

## 1.3 Leave these in place for active development
Keep active:
- `backend/api_server.py`
- `backend/webcam_pro_final.py`
- `mobile/app/*` core runtime files
- `mobile/app/components/*`
- `mobile/app/services/webrtc.ts`
- `mobile/app/hooks/useSpeechRecognition.ts`
- `mobile/package.json`
- `web/app.js`, `web/index.html`, `web/camera.js`, `web/captions.js`, `web/googleSttSource.js`, `web/style.css` only if web support remains in scope

## 1.4 Add clear status markers
At top of archived files, prepend a one-line comment where language permits, for example:
- `# ARCHIVED PROTOTYPE — not part of canonical runtime`
- `// ARCHIVED PROTOTYPE — not part of canonical runtime`

---

# Phase 2 — Introduce target backend structure (without breaking behavior)

Create this new backend structure under `backend/app/`:

```text
backend/
  app/
    main.py
    core/
      config.py
      logging.py
      auth.py
    api/
      routes/
        health.py
        inference.py
        webrtc.py
        stream.py
        sessions.py
    runtime/
      state.py
    services/
      event_bus.py
      frame_buffer.py
      inference_orchestrator.py
      translation_service.py
      transcript_service.py
      session_service.py
    adapters/
      legacy_inference_adapter.py
    schemas/
      requests.py
      responses.py
      events.py
  legacy/
    webcam_pro_final.py
  README.md
```

## Notes
- Move `backend/webcam_pro_final.py` to `backend/legacy/webcam_pro_final.py`.
- Do not rewrite its internals in this phase.
- `legacy_inference_adapter.py` should wrap and normalize the interface exposed by the legacy file.

---

# Phase 3 — Split `api_server.py` by responsibility

## 3.1 Extract Pydantic request/response models
Move request schemas out of `api_server.py` into:
```text
backend/app/schemas/requests.py
backend/app/schemas/responses.py
backend/app/schemas/events.py
```

Include at minimum:
- `OfferRequest`
- `StartRequest`
- `ThresholdRequest`
- `StatusResponse`
- `StreamEvent`

## 3.2 Extract event bus
Move `EventBus` into:
```text
backend/app/services/event_bus.py
```

## 3.3 Extract WebRTC frame buffer
Move `WebRTCFrameBuffer` into:
```text
backend/app/services/frame_buffer.py
```

## 3.4 Extract translation wrapper
Move `OllamaTranslator` and any translation adapter logic into:
```text
backend/app/services/translation_service.py
```

The service should expose a clean interface like:
- `check_health()`
- `translate_gloss_tokens_async(tokens, callback)`

## 3.5 Extract inference lifecycle/orchestrator
Move `InferencePipeline` into:
```text
backend/app/services/inference_orchestrator.py
```

This module should depend on:
- `EventBus`
- `WebRTCFrameBuffer`
- `legacy_inference_adapter`
- `translation_service`
- runtime state object

Do not let FastAPI route modules directly touch the legacy inference code.

## 3.6 Extract global runtime state
Create:
```text
backend/app/runtime/state.py
```

This module should own singleton-ish process state:
- event bus
- pipeline/orchestrator instance
- active peer connections set
- active WebRTC frame buffer reference
- app config snapshot

## 3.7 Extract route modules
Create route modules:

### `backend/app/api/routes/webrtc.py`
Own only:
- `/offer`

### `backend/app/api/routes/inference.py`
Own only:
- `/start`
- `/stop`
- `/threshold`
- `/clear`
- `/reset`
- `/manual_sign` (if retained)

### `backend/app/api/routes/stream.py`
Own only:
- `/stream`
- `/video_feed`

### `backend/app/api/routes/health.py`
Own only:
- `/`
- `/status`
- `/health`

### `backend/app/api/routes/sessions.py`
For new persistence features:
- `GET /sessions`
- `GET /sessions/{id}`
- `POST /sessions/{id}/save`
- `DELETE /sessions/{id}`

## 3.8 Create clean app bootstrap
`backend/app/main.py` should:
- initialize config/logging
- create FastAPI app
- mount middleware
- include routers
- define lifespan shutdown

Then make `backend/api_server.py` a tiny compatibility entrypoint that imports and runs `backend.app.main:app`.

Target:
- `backend/api_server.py` becomes less than ~100 lines.

---

# Phase 4 — Authentication and database migration to Supabase

## 4.1 Replace backend-managed Google OAuth with Supabase Auth
Do **not** port `web/backend/auth_google.py` into the new backend.

Target model:
- mobile/web clients authenticate with Supabase Auth
- backend accepts `Authorization: Bearer <access_token>`
- backend validates token and extracts `user_id`
- backend persists session/transcript rows associated with that user

## 4.2 Add backend auth module
Create:
```text
backend/app/core/auth.py
```

Responsibilities:
- parse bearer token
- validate Supabase JWT
- resolve authenticated user id
- expose dependency/helper like `require_current_user()`

If token verification details are ambiguous in the current stack, stop and ask before implementing ad-hoc auth.

## 4.3 Add Supabase client separation
Create two config domains:
- frontend public client config
- backend server config

Rules:
- frontend uses only Supabase public/publishable key
- backend uses service role secret only on server
- never expose service role to client code

## 4.4 Create database schema migration plan
Add SQL migrations or a schema doc for these tables:

### `profiles`
- `id uuid primary key references auth.users(id) on delete cascade`
- `display_name text`
- `avatar_url text`
- `created_at timestamptz`

### `translation_sessions`
- `id uuid primary key`
- `user_id uuid references auth.users(id) on delete cascade`
- `client_type text check (client_type in ('mobile','web'))`
- `mode text check (mode in ('asl','voice'))`
- `status text`
- `started_at timestamptz`
- `ended_at timestamptz`
- `metadata jsonb`

### `session_events`
- `id bigint generated`
- `session_id uuid references translation_sessions(id) on delete cascade`
- `seq integer`
- `event_type text`
- `content text`
- `confidence real null`
- `created_at timestamptz`
- `metadata jsonb`

### `saved_transcripts`
- `id uuid primary key`
- `user_id uuid references auth.users(id) on delete cascade`
- `session_id uuid null references translation_sessions(id) on delete set null`
- `title text`
- `body text`
- `created_at timestamptz`

## 4.5 Add RLS policy plan
Write policies so authenticated users can only access their own rows.

Do not leave public read/write access.

---

# Phase 5 — Frontend thinning

## 5.1 Mobile remains primary client
Keep `mobile/` as the primary product client.

## 5.2 Remove backend/business logic from frontend
The frontend should only:
- acquire camera/mic
- authenticate with Supabase
- start/stop a session
- stream frames/audio
- subscribe to backend events
- render results
- persist only lightweight local UI preferences

The frontend should **not**:
- buffer/sign-spot locally
- maintain backend inference state machines
- own sentence boundary logic
- do auth by talking directly to custom Google OAuth routes

## 5.3 Introduce frontend API client layer
Create a dedicated mobile client API layer, for example:
```text
mobile/app/services/api.ts
mobile/app/services/auth.ts
mobile/app/services/session.ts
```

Responsibilities:
- attach bearer token
- start/stop session requests
- fetch saved transcripts from backend
- manage Supabase session state

## 5.4 Move saved translations off local-only storage
Current `TranslationContext.tsx` can remain as cache/UI state temporarily, but primary persistence should move to backend + Supabase.

Add sync rules:
- optimistic local save is allowed
- backend is source of truth for signed-in users
- anonymous local-only mode is optional and should be explicit

## 5.5 Web client decision
If web support is **not** part of MVP, archive `web/`.
If web support **is** part of MVP:
- refactor it later to use the same auth/session contract as mobile
- do not keep custom backend Google OAuth flow

---

# Phase 6 — Documentation for humans and AI

Create a lean docs set under:
```text
docs/
```

## Required docs

### `docs/00-overview.md`
One-page project overview:
- what the product is
- primary runtime paths
- what folders are canonical
- what is archived

### `docs/10-repo-map.md`
Folder-by-folder map with status:
- active
- legacy
- archived
- generated

### `docs/20-backend-runtime-flow.md`
Explain:
- auth check
- session start
- WebRTC frame flow
- inference pipeline
- translation
- SSE events
- persistence

### `docs/30-api-contract.md`
Document endpoints and event payloads.

### `docs/40-auth-and-data-model.md`
Document:
- Supabase auth model
- bearer token expectations
- DB tables
- RLS rules

### `docs/50-module-ownership.md`
For every major file/module:
- purpose
- inputs/outputs
- owned by which layer
- allowed dependencies
- forbidden dependencies

### `docs/adr/`
Add short Architecture Decision Records:
- ADR-001 canonical backend
- ADR-002 Supabase auth
- ADR-003 mobile as primary client
- ADR-004 frontend thin-client principle

## AI-efficient documentation rules

1. Keep each doc short and scoped.
2. Prefer Mermaid diagrams over long prose.
3. Each file must start with a 3-6 line “AI summary” block:
   - purpose
   - key exports
   - callers
   - dependencies
   - side effects
4. Avoid duplicated explanations across files.
5. Maintain one authoritative API contract doc.
6. Maintain one authoritative repo map doc.
7. Mark archived code clearly to reduce context pollution.

---

# Phase 7 — Diagrams

Create Mermaid diagrams in `docs/diagrams/` or markdown docs.

Required diagrams:

## 7.1 Current-state repo diagram
Show:
- mobile client
- web client
- backend/api_server.py
- web/backend/stt_backend.py
- split contracts

## 7.2 Target auth flow diagram
Show:
- user signs in via Supabase Auth
- client gets access token
- client sends bearer token to backend
- backend validates token
- backend creates/fetches session row
- backend streams results

## 7.3 Target ASL inference flow diagram
Show:
- camera frames
- WebRTC offer
- backend frame buffer
- tracker
- feature extractor
- sign spotter
- classifier
- gloss buffer
- translator
- SSE to frontend
- DB event persistence

## 7.4 Session persistence diagram
Show:
- session start
- event append
- save transcript
- query history

---

# Phase 8 — Minimum test coverage to add during refactor

Add tests for the new backend modules.

## Must-have tests

### Auth
- valid bearer token accepted
- missing token rejected
- invalid token rejected

### Event bus
- subscriber receives event
- unsubscribe works
- overflow does not crash app

### Session routes
- authenticated user can create/read own session
- user cannot read another user’s session

### Inference orchestrator
- start while running returns conflict
- stop while stopped is safe
- clear/reset mutate runtime state as expected

### Route smoke tests
- `/status`
- `/stream`
- `/offer`
- `/start`
- `/stop`

---

# Stop-and-ask conditions

Stop and ask the user if any of the following are true:

1. Web support must remain in MVP and removing `web/backend/` would break a required demo path.
2. The current backend depends on unpublished local model/tool paths that are missing from the repo.
3. Supabase token verification cannot be implemented cleanly with the currently chosen client stack.
4. The refactor would require rewriting the legacy inference engine instead of wrapping it.

---

# End-state definition of done

This refactor pass is done when:

1. There is one canonical backend under `backend/app/`
2. `backend/api_server.py` is a thin entrypoint
3. `web/backend/` is archived
4. Supabase auth/data flow is designed and scaffolded
5. frontend is thinner and no longer owns backend logic
6. repo documentation is compact, structured, and AI-friendly
7. diagrams exist and reflect the target architecture
8. PRD and repo map are updated to match the new structure

