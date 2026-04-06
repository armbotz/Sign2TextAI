# Sign2TextAI App Repo — Archive / Keep / Rebuild Plan (v2)

## Final decisions

### Keep and refactor
These are the files/folders that contain the real product path and should remain the basis of the app:

- `backend/api_server.py` — keep behavior, split into modules
- `backend/webcam_pro_final.py` — keep inference logic, split reusable pieces out
- `mobile/app/index.tsx` — keep as primary mobile UX shell
- `mobile/app/saved.tsx`
- `mobile/app/settings.tsx`
- `mobile/app/_layout.tsx`
- `mobile/app/TranslationContext.tsx`
- `mobile/app/components/BottomControls.tsx`
- `mobile/app/components/TranslationBubble.tsx`
- `mobile/app/services/webrtc.ts`
- `mobile/app/types.ts`

### Keep only as historical reference, not production runtime
These contain useful ideas or logic, but should not remain in the active runtime path:

- `web/index.html` — visual layout reference only
- `web/style.css` — styling reference only
- `web/app.js` — interaction-flow reference only
- `web/captions.js` — small UI utility reference only
- `web/camera.js` — browser media utility reference only
- `web/backend/auth_google.py` — archive; do not keep this auth approach
- `web/backend/stt_backend.py` — archive; do not keep as runtime backend
- `web/backend/tts_backend.py` — archive; extract ideas only
- `web/backend/translate.py` — archive; extract ideas only
- `web/backend/asl_inference.py` — archive; reference only
- `web/backend/asl_smoke_test.py` — archive or convert into backend tests

### Archive completely
These should be moved out of active code paths into `archive/`:

- entire `web/backend/`
- current `web/` vanilla app once the React rewrite starts

Recommended archive target:

- `archive/web-vanilla-prototype/`
- `archive/web-backend-prototype/`

### Delete or archive as template noise
These look like Expo starter leftovers or non-core utilities and should not stay in the active architecture:

- `mobile/components/external-link.tsx`
- `mobile/components/haptic-tab.tsx`
- `mobile/components/hello-wave.tsx`
- `mobile/components/parallax-scroll-view.tsx`
- `mobile/components/themed-text.tsx`
- `mobile/components/themed-view.tsx`
- `mobile/components/ui/*`
- `mobile/constants/theme.ts`
- `mobile/hooks/use-color-scheme.ts`
- `mobile/hooks/use-color-scheme.web.ts`
- `mobile/hooks/use-theme-color.ts`
- `mobile/scripts/reset-project.js`

### Candidate for replacement
- `mobile/app/hooks/useSpeechRecognition.ts`
  - keep only as a temporary fallback if needed during migration
  - final architecture should move STT/TTS/translation responsibility to backend services

### Likely dead / utility only
- `backend/gemini_test.py` — archive or delete after extracting any useful prompt/config info

---

## Why the current dual-backend setup must go

There are effectively two backend stories in the repo:

1. `backend/api_server.py` + `backend/webcam_pro_final.py`
   - this is the active ASL inference server path
   - mobile already talks to it for camera/WebRTC/SSE

2. `web/backend/*`
   - this is a second backend with its own auth, STT, TTS, and translation flow
   - it is not aligned with the mobile contract
   - it is not aligned with the ASL backend contract
   - it creates duplicated configuration, duplicated auth, and duplicated runtime assumptions

Conclusion:
- keep **one backend only**
- the future web app and mobile app must use the **same backend contract**
- `web/backend` becomes a reference archive, not a runtime dependency

---

## Final target structure

```text
apps/
  backend/
    app/
      core/
      api/
      services/
      providers/
      models/
      schemas/
      tests/
    api_server.py         # thin compatibility entrypoint only
    webcam_pro_final.py   # legacy inference source to be split up
    README.md
    .env.example

  mobile/
    app/
      index.tsx
      saved.tsx
      settings.tsx
      _layout.tsx
      TranslationContext.tsx
      components/
      services/
      auth/
    README.md
    DOCUMENTATION.md

  web/
    src/
      components/
      pages/
      hooks/
      services/
      auth/
      styles/
    public/
    README.md

archive/
  web-vanilla-prototype/
  web-backend-prototype/
```

---

## Final product direction

- **mobile app**: Expo / React Native
- **web app**: React JS rewrite
- **backend**: single FastAPI runtime
- **auth**: Supabase
- **database**: Supabase Postgres
- **realtime ASL**: backend-owned pipeline
- **voice STT / translation / TTS**: backend-owned services
- **future model extensibility**: provider slot for word-level model and seq2seq model
