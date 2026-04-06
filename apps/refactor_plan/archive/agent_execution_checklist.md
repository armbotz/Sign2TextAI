# Agent Execution Checklist

Use this as the concrete step-by-step checklist while executing the refactor.

## Checkpoint 1 — Archive and stabilize repo shape
- [ ] Create `archive/web_prototype_backend/`
- [ ] Create `archive/web_prototype/`
- [ ] Create `archive/mobile_template/`
- [ ] Move `web/backend/*` into `archive/web_prototype_backend/`
- [ ] Move `web/textSource.js` into `archive/web_prototype/`
- [ ] Move Expo template leftovers from `mobile/` into `archive/mobile_template/`
- [ ] Keep `mobile/app/index.tsx`, `saved.tsx`, `settings.tsx`, `TranslationContext.tsx`, `services/webrtc.ts`, `hooks/useSpeechRecognition.ts`, `components/BottomControls.tsx`, `components/TranslationBubble.tsx`
- [ ] Keep `backend/api_server.py`, `backend/webcam_pro_final.py`
- [ ] Move `backend/gemini_test.py` into `archive/experiments/` or delete after confirmation

### Acceptance
- [ ] No imports in active runtime point into `archive/`
- [ ] App still builds after archive moves (or expected build failures are documented before next phase)

---

## Checkpoint 2 — Create target backend module skeleton
Create:
- [ ] `backend/app/main.py`
- [ ] `backend/app/core/config.py`
- [ ] `backend/app/core/logging.py`
- [ ] `backend/app/core/auth.py`
- [ ] `backend/app/api/routes/health.py`
- [ ] `backend/app/api/routes/inference.py`
- [ ] `backend/app/api/routes/webrtc.py`
- [ ] `backend/app/api/routes/stream.py`
- [ ] `backend/app/api/routes/sessions.py`
- [ ] `backend/app/runtime/state.py`
- [ ] `backend/app/services/event_bus.py`
- [ ] `backend/app/services/frame_buffer.py`
- [ ] `backend/app/services/inference_orchestrator.py`
- [ ] `backend/app/services/translation_service.py`
- [ ] `backend/app/services/transcript_service.py`
- [ ] `backend/app/services/session_service.py`
- [ ] `backend/app/adapters/legacy_inference_adapter.py`
- [ ] `backend/app/schemas/requests.py`
- [ ] `backend/app/schemas/responses.py`
- [ ] `backend/app/schemas/events.py`
- [ ] `backend/legacy/webcam_pro_final.py`

### Acceptance
- [ ] New package structure exists
- [ ] Legacy inference file is moved under `backend/legacy/`
- [ ] No behavior changed yet

---

## Checkpoint 3 — Split `api_server.py`
Move code into modules:
- [ ] request models -> `schemas/requests.py`
- [ ] response models -> `schemas/responses.py`
- [ ] event models -> `schemas/events.py`
- [ ] `EventBus` -> `services/event_bus.py`
- [ ] `WebRTCFrameBuffer` -> `services/frame_buffer.py`
- [ ] translation wrapper -> `services/translation_service.py`
- [ ] pipeline lifecycle -> `services/inference_orchestrator.py`
- [ ] global runtime state -> `runtime/state.py`
- [ ] route handlers -> route modules
- [ ] app bootstrap -> `app/main.py`
- [ ] shrink `backend/api_server.py` to thin compatibility entrypoint

### Acceptance
- [ ] `backend/api_server.py` is thin (target < 100 LOC)
- [ ] Route behavior preserved
- [ ] Inference still starts/stops
- [ ] `/offer`, `/start`, `/stop`, `/stream`, `/status`, `/clear`, `/reset` still exist

---

## Checkpoint 4 — Auth and Supabase scaffolding
- [ ] Add Supabase client config separation (frontend public vs backend secret)
- [ ] Implement bearer-token auth helper in `backend/app/core/auth.py`
- [ ] Add auth dependency/middleware to protected routes
- [ ] Scaffold DB schema / migrations for `profiles`, `translation_sessions`, `session_events`, `saved_transcripts`
- [ ] Add RLS policy definitions or migration scripts

### Acceptance
- [ ] Protected session/history routes reject unauthenticated requests
- [ ] Authenticated user context exposes stable `user_id`
- [ ] No service role secret appears in frontend code

---

## Checkpoint 5 — Thin mobile client
- [ ] Create `mobile/app/services/api.ts`
- [ ] Create `mobile/app/services/auth.ts`
- [ ] Create `mobile/app/services/session.ts`
- [ ] Route all HTTP calls through one API layer
- [ ] Move persistence expectations from local-only to backend-backed for signed-in users
- [ ] Keep `TranslationContext` only as UI/local cache layer

### Acceptance
- [ ] Mobile no longer hardcodes random backend calls in many places
- [ ] Mobile auth state is separate from capture logic
- [ ] Save/history flow can target backend contract

---

## Checkpoint 6 — Documentation and diagrams
- [ ] Add `docs/00-overview.md`
- [ ] Add `docs/10-repo-map.md`
- [ ] Add `docs/20-backend-runtime-flow.md`
- [ ] Add `docs/30-api-contract.md`
- [ ] Add `docs/40-auth-and-data-model.md`
- [ ] Add `docs/50-module-ownership.md`
- [ ] Add `docs/adr/ADR-001...ADR-004`
- [ ] Add Mermaid diagrams for current state, target auth flow, target inference flow, target persistence flow
- [ ] Add AI summary blocks to all major active source files

### Acceptance
- [ ] Docs clearly separate active vs archived code
- [ ] API contract is documented once
- [ ] Auth/data model is documented once

---

## Stop-and-ask triggers
- [ ] Web frontend must remain first-class MVP client
- [ ] Legacy model code cannot be wrapped without rewriting
- [ ] Supabase auth integration conflicts with current client stack
- [ ] Required local model/tool paths are missing from repo

If any stop-and-ask trigger occurs, pause and ask the user before proceeding.

