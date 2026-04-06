# Sign2TextAI Master Refactor Program (v2)

This is the final execution program for the app repo.

## Objective

Move from a fragmented prototype codebase to a single product platform with:

- one backend
- one mobile app (Expo)
- one web app (React JS)
- one auth system (Supabase)
- one database (Supabase Postgres)
- one realtime contract for ASL, voice STT, translation, and TTS
- one documentation system that stays current as code changes

This fits the project’s MVP and audience-driven capstone framing: deliver a coherent minimum viable product for everyday DHH communication rather than a pile of disconnected prototypes. fileciteturn0file44 The course also emphasizes MVP definition, requirements discipline, and Agile/technical debt management, which this plan now directly supports. fileciteturn0file23turn0file26turn0file31

---

## Program principles

1. **Backend first**
   - fix architecture before frontends
   - preserve working inference behavior while modularizing it

2. **Single contract**
   - web and mobile must call the same backend API/events contract
   - no feature should exist in only one client unless explicitly declared web-only or mobile-only

3. **Feature flags for local testing**
   - auth can be turned off
   - API-key-dependent providers can be turned off
   - STT/translation/TTS can fall back to mock providers for local testing

4. **Backend owns processing**
   - frontend streams audio/video and renders events
   - frontend does not own translation logic, sentence assembly, or ASL inference state

5. **Model-provider architecture**
   - current word-level model remains first-class
   - future seq2seq model plugs into same interface

---

## Final sequence of work

### Phase 1 — Backend refactor and unification
Deliverable:
- modular FastAPI backend under `backend/app/`
- no second runtime backend
- stable ASL pipeline preserved
- auth/provider flags defined in `.env`
- model plugin architecture in place

Gate to pass:
- existing ASL start/stop/status/stream/video behavior still works
- mock providers allow local end-to-end smoke testing with minimal setup

### Phase 2 — Mobile stabilization against the new backend
Deliverable:
- mobile app uses the new backend contract cleanly
- settings and auth flow updated
- quick smoke test passes for ASL mode
- voice mode integrated against backend-owned services or clearly feature-flagged during migration

Gate to pass:
- mobile can sign in / bypass auth per env
- mobile can connect to backend and receive events
- no route depends on `web/backend`

### Phase 3 — Web rewrite in React JS
Deliverable:
- archive current vanilla web app
- create new React JS web app with same visual language
- desktop and mobile web layouts both supported
- same backend contract as mobile

Gate to pass:
- web app supports auth, ASL, STT, translation, and TTS
- no direct dependency on the archived web backend

### Phase 4 — Documentation and project governance lock-in
Deliverable:
- technical docs updated
- PRD updated
- architecture diagrams updated
- documentation rules enforced for future changes

Gate to pass:
- adding a new route, provider, or screen now has a required doc update path

---

## High-level acceptance criteria

By the end of this refactor program:

- `web/backend` is fully archived
- `backend/api_server.py` is no longer a 1.7k-line all-in-one file
- mobile and web use the same backend contract
- Supabase auth is the only auth path
- backend can run in:
  - local no-auth mock mode
  - local auth-on demo mode
  - full production mode
- backend supports:
  - current word-level ASL pipeline
  - future seq2seq pipeline plug-in slot
- documentation is concise, current, and AI-readable
