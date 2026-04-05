# Sign2TextAI App Repo Audit and Consolidation Decisions

## Executive summary

The uploaded app repo is not one coherent application. It is **three overlapping tracks**:

1. **`mobile/`** — the strongest product candidate.
2. **`backend/`** — the active ASL inference backend used by mobile.
3. **`web/` + `web/backend/`** — an older web prototype with its own partially separate backend contract.

The repo currently suffers from a **split-brain architecture**:
- `mobile/` talks to `backend/api_server.py`
- `web/` ASL mode expects `backend/api_server.py`-style routes
- `web/` voice/auth mode expects `web/backend/stt_backend.py`-style routes

That means the current web app does **not** cleanly target one backend contract.

## High-confidence findings

### Canonical production candidates

#### Keep as canonical
- `backend/api_server.py`
- `backend/webcam_pro_final.py`
- `mobile/app/index.tsx`
- `mobile/app/saved.tsx`
- `mobile/app/settings.tsx`
- `mobile/app/TranslationContext.tsx`
- `mobile/app/components/BottomControls.tsx`
- `mobile/app/components/TranslationBubble.tsx`
- `mobile/app/hooks/useSpeechRecognition.ts`
- `mobile/app/services/webrtc.ts`
- `mobile/app/_layout.tsx`
- `mobile/package.json`

#### Keep but rewrite/update
- `backend/README.md`
- `mobile/README.md`
- `mobile/DOCUMENTATION.md`
- `web/README.md`

### Archive / deprecate

#### `web/backend/` should be archived, not extended
Files:
- `web/backend/stt_backend.py`
- `web/backend/auth_google.py`
- `web/backend/tts_backend.py`
- `web/backend/translate.py`
- `web/backend/asl_inference.py`
- `web/backend/asl_smoke_test.py`

Reason:
- This is a **parallel backend stack**, not the same backend used by mobile.
- It implements its own auth, STT, TTS, translation, and ASL inference entrypoints.
- None of it is imported by `backend/api_server.py`.
- If the team unifies around one backend, this folder becomes technical debt immediately.

**Conclusion:**
`web/backend/` is **not literally useless**, because it contains reference implementations and ideas. But it is **not part of the backend you should keep building on**. It should be moved to `archive/web-prototype-backend/` or similar.

#### Likely delete or archive
- `backend/gemini_test.py` — isolated test / prototype only.
- `web/textSource.js` — not used by current `web/app.js`.
- `web/package.json` — currently suspicious/stale for the browser app; contains `@google-cloud/text-to-speech`, which belongs on the server, not the browser.

### Mobile template leftovers / likely removable
These appear to be Expo template leftovers and not part of your actual app logic:
- `mobile/components/external-link.tsx`
- `mobile/components/haptic-tab.tsx`
- `mobile/components/hello-wave.tsx`
- `mobile/components/parallax-scroll-view.tsx`
- `mobile/components/themed-text.tsx`
- `mobile/components/themed-view.tsx`
- `mobile/components/ui/collapsible.tsx`
- `mobile/components/ui/icon-symbol.ios.tsx`
- `mobile/components/ui/icon-symbol.tsx`
- `mobile/constants/theme.ts`
- `mobile/hooks/use-color-scheme.ts`
- `mobile/hooks/use-color-scheme.web.ts`
- `mobile/hooks/use-theme-color.ts`
- `mobile/scripts/reset-project.js`

These should either be deleted or moved to `archive/mobile-template/`.

## Current runtime map

### Mobile runtime path
- `mobile/app/index.tsx`
  - starts local camera
  - connects WebRTC via `mobile/app/services/webrtc.ts`
  - opens SSE stream from backend
  - posts to `/start`, `/stop`, `/clear`
- `mobile/app/services/webrtc.ts`
  - sends WebRTC offer to backend `/offer`
- `backend/api_server.py`
  - accepts `/offer`
  - uses a frame buffer
  - runs ASL pipeline in background thread
  - streams SSE events back to client
- `backend/webcam_pro_final.py`
  - contains sign model runtime / feature extraction / classification logic

This is the only path that currently looks like a coherent end-to-end product candidate.

### Web runtime path
- `web/app.js` uses:
  - `/offer`, `/start`, `/stop`, `/stream`, `/clear` for ASL mode
  - `/auth/login`, `/auth/me`, `/auth/logout` for auth
  - `/ws/stt` for voice mode
- `backend/api_server.py` only provides the ASL/WebRTC/SSE routes
- `web/backend/stt_backend.py` provides auth + STT + translation + TTS, but **not** the same ASL/WebRTC contract

**Conclusion:** the web app is coupled to two incompatible backends.

## What is actually useful in `backend/`

### Useful and should be preserved
#### `backend/api_server.py`
Useful logic inside it:
- FastAPI app bootstrap
- SSE event bus
- WebRTC frame buffering
- start/stop lifecycle
- inference thread orchestration
- threshold/reset/clear endpoints
- model caching semantics

What is wrong with it:
- ~1770 lines in one file
- transport, inference orchestration, translation, lifecycle, schemas, and API routes all mixed together
- duplicate imports
- mocked compatibility shims embedded directly in the file
- difficult to test

#### `backend/webcam_pro_final.py`
Useful logic inside it:
- model definitions / classifier loading
- tracking / feature extraction / sign spotting
- clip preprocessing / segment classification
- camera and overlay helpers

What is wrong with it:
- still very large
- legacy naming and mixed responsibilities
- not shaped as a reusable service module

### Not useful for the forward path
#### `backend/gemini_test.py`
- standalone experiment
- no evidence of integration into the active runtime
- should be removed from the main path

## Recommended consolidation decision

### Canonical stack

#### Backend (single source of truth)
Use only:
- `backend/` as the backend root
- `api_server.py` logic as the current system to refactor
- `webcam_pro_final.py` as a legacy inference engine to wrap behind a cleaner adapter

#### Frontend
Use:
- `mobile/` as the main supported client

Optional later:
- keep `web/` only if the team explicitly decides to support a browser client in MVP scope
- otherwise archive it now

### Authentication decision
Do **not** keep the current backend-managed Google OAuth flow from `web/backend/auth_google.py` / `stt_backend.py`.
Move to:
- Supabase Auth on client
- backend verifies Supabase bearer token
- backend persists user/session/transcript data via Supabase Postgres

## Deletion / archive recommendation

### Delete immediately or archive with no active references
- `backend/gemini_test.py`
- `web/textSource.js`
- Expo template leftovers listed above

### Archive as legacy reference, not active code
- `web/backend/*`
- possibly `web/*` if web client is not in MVP

### Keep and refactor
- `backend/api_server.py`
- `backend/webcam_pro_final.py`
- `mobile/app/*` core files

## Refactor priorities

1. **Choose one backend contract**
2. **Choose one auth system**
3. **Move frontend to thin client model**
4. **Split `api_server.py` by responsibility**
5. **Wrap `webcam_pro_final.py` instead of letting routes call legacy logic directly**
6. **Add persistence and auth before adding more frontend features**

## Bottom line

### Your original assumptions, confirmed with nuance
- “Most files inside backend are useless” → **No**. In `backend/`, the key files are actually `api_server.py` and `webcam_pro_final.py`, and they are the core of the current working path.
- “`web/backend` is completely useless” → **Not totally**, but for the refactor path it should be treated as **archived prototype code**, not active product code.
- “webapp folder has technical debt” → **Yes**, and more importantly it is architecturally inconsistent because it depends on two backend contracts.

