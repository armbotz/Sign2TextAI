# Phase 2 — Mobile Stabilization and Quick Validation (v2)

## Goal

Make the mobile app cleanly consume the new single-backend contract with as few UI changes as possible.

The backend owns:
- ASL inference
- STT
- translation
- TTS
- auth validation
- session management

The mobile app owns:
- permissions
- camera/audio capture
- streaming setup
- event rendering
- saved-history UX
- settings UX

---

## Files to keep active

- `mobile/app/index.tsx`
- `mobile/app/saved.tsx`
- `mobile/app/settings.tsx`
- `mobile/app/_layout.tsx`
- `mobile/app/TranslationContext.tsx`
- `mobile/app/components/BottomControls.tsx`
- `mobile/app/components/TranslationBubble.tsx`
- `mobile/app/services/webrtc.ts`

---

## Files to demote or remove

### Temporary fallback only
- `mobile/app/hooks/useSpeechRecognition.ts`

Target outcome:
- no longer primary STT path
- keep only behind a fallback flag if needed during migration

### Archive/delete template leftovers
- all Expo starter components and theme helper files identified in the repo audit

---

## Mobile refactor tasks

### Step 1 — Separate view state from transport state
Split `app/index.tsx` responsibilities into:

- `hooks/useRealtimeSession.ts`
  - starts/stops backend session
  - manages SSE subscription
  - holds backend status

- `hooks/useCameraTransport.ts`
  - manages WebRTC media setup and teardown

- `hooks/useAppMode.ts`
  - tracks `asl | voice`
  - ensures mode-specific controls are clean

Keep screen file thin.

### Step 2 — Replace hard-coded backend assumptions
Current settings store one backend URL only.

Add a typed config layer:
- backend base URL
- auth enabled/disabled display state
- current environment label
- optional debug flags

Prefer `EXPO_PUBLIC_*` for build-time public client config and AsyncStorage override for runtime dev URL.

### Step 3 — Add Supabase auth to mobile
Create:
- `mobile/app/auth/supabase.ts`
- `mobile/app/auth/useAuth.ts`
- `mobile/app/auth/AuthGate.tsx`

Requirements:
- auth can be fully disabled for local testing
- if auth required, mobile gets Supabase session and sends bearer token to backend
- settings screen must show auth mode and backend mode

### Step 4 — Align mobile with backend-owned STT/TTS/translation
Target contract:
- for ASL mode: video stream + event stream
- for voice mode: audio stream + event stream
- mobile does not assemble translations itself

If full backend voice streaming is not ready yet:
- keep frontend STT only as a temporary fallback flag
- clearly label it `temporary_migration_fallback`
- do not treat it as final architecture

### Step 5 — Clean saved translations
Current `TranslationContext` uses seeded demo data and in-memory behavior.

Replace with:
- empty initial state
- persisted local storage keyed by authenticated user or demo user
- backend-sourced session IDs where available

### Step 6 — Simplify settings
Settings screen must expose:
- backend URL override
- auth enabled/required status (read-only if controlled by build/env)
- current signed-in user
- environment mode
- reset local session state

### Step 7 — Quick smoke test
Run a minimal manual test after backend refactor:

#### ASL mode
- launch app
- set backend URL
- start session
- backend `/start` succeeds
- camera stream visible
- SSE events received
- translation bubble updates
- stop/resume works

#### Voice mode
- if backend voice path ready: confirm audio events and returned captions
- if not ready: explicitly verify fallback path only as temporary migration support

#### Auth off mode
- backend with `AUTH_REQUIRED=false`
- mobile connects and works without login

#### Auth on mode
- Supabase sign-in works
- bearer token reaches backend
- protected routes succeed

---

## Stop-and-ask conditions

Stop and ask if:
- mobile WebRTC audio streaming cannot be aligned with backend voice design without a larger contract decision
- Expo permissions or library constraints force a materially different auth or streaming approach than planned
- the team wants voice to remain frontend-owned permanently (that would conflict with the agreed target)

---

## Phase-2 acceptance criteria

- mobile works against the refactored backend
- no runtime dependency on `web/backend`
- ASL mode is working end-to-end
- auth-on and auth-off both work
- voice mode is either backend-owned or clearly isolated as temporary fallback during migration
