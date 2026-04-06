# PRD — Sign2TextAI Platform (v2)

## 1. Product summary

Sign2TextAI is a communication platform for Deaf and hard-of-hearing users and non-signers. It provides:
- real-time ASL-to-text captioning
- real-time speech-to-text captioning
- optional translation between supported languages
- text-to-speech output
- mobile and web clients backed by one unified backend

The purpose is to enable fast, private, reliable communication in everyday contexts such as clinics, classrooms, and daily interactions. This remains tightly aligned with the team’s original problem statement. fileciteturn0file44

---

## 2. Product vision

Create a single cross-platform communication tool that reduces the friction of everyday conversations between ASL users and non-signers, while remaining simple enough to demonstrate as a coherent MVP in senior design. That fits the course’s MVP focus and product-development lifecycle expectations. fileciteturn0file23turn0file27

---

## 3. Intended audience

### Primary audience
- Deaf and hard-of-hearing ASL users
- hearing non-signers interacting with ASL users

### Secondary audience
- students and instructors
- clinic staff and patients
- demo/recruiter/showcase audience

Audience-centered design is essential because this product’s value depends on actual adoption behavior and communication outcomes, not just technical novelty. fileciteturn0file29

---

## 4. Stakeholders

- student product team
- senior design instructor / evaluators
- showcase visitors and recruiters
- DHH users and communication partners
- future maintainers

---

## 5. Problem statement

Everyday customer interactions often lack available and affordable accommodations for Deaf and hard-of-hearing people in clinics, classes, and everyday life. Human interpreters can be expensive and may not be available for every situation, which leads to miscommunication, confusion, and delays. How can we enable fast, private, reliable two-way communication between ASL users and non-signers during everyday interactions? Build a real-time translator app that uses your camera to translate ASL into live captions with a simple UI to streamline communication. fileciteturn0file44

---

## 6. Product goals

1. Deliver one coherent platform with one backend and two clients.
2. Support both ASL and voice interaction modes.
3. Keep the UI simple enough for real-world demo use.
4. Make local testing easy through feature flags and mock providers.
5. Make backend architecture extensible enough to support both current word-level ASL and future seq2seq ASL.

---

## 7. Non-goals

- perfect production-grade multi-party conferencing
- complete multilingual translation across arbitrary domains
- medically or legally certified interpretation
- fully production-ready scale-out infrastructure
- claiming a seq2seq ASL model is production-ready before one exists

---

## 8. MVP definition

### Mobile app (Expo)
Must support:
- sign in/out when auth is enabled
- ASL mode
- voice mode
- caption display
- translation display
- TTS playback control
- save/clear session content
- backend URL / environment settings for demo use

### Web app (React JS)
Must support:
- sign in/out when auth is enabled
- desktop and mobile-web responsive layouts
- ASL mode
- voice mode
- caption display
- translation display
- TTS playback control
- save/clear session content

### Backend
Must support:
- single unified runtime
- Supabase auth verification
- user-scoped saved data
- ASL realtime session handling
- voice STT / translation / TTS service orchestration
- `.env`-controlled feature flags
- current word-level ASL provider
- seq2seq provider slot / stub

---

## 9. Functional requirements

### FR1 — Authentication
- System shall support Supabase authentication.
- System shall allow auth bypass in local test mode via environment flags.

### FR2 — ASL realtime inference
- System shall accept client video streams.
- System shall process sign inference in the backend.
- System shall emit realtime caption events to clients.

### FR3 — Voice STT
- System shall support voice transcription through backend-owned providers.
- System shall allow a mock STT provider for local testing.

### FR4 — Translation
- System shall support translation providers selected by environment flags.
- System shall allow mock or local providers when external keys are unavailable.

### FR5 — TTS
- System shall support backend-owned TTS.
- System shall allow TTS to be enabled/disabled by environment.

### FR6 — Save history
- System shall support saving and viewing prior translation/caption sessions.
- Saved data shall be scoped to the authenticated user when auth is enabled.

### FR7 — Shared backend contract
- Mobile and web shall use the same backend contract for realtime events and control routes.

### FR8 — Model extensibility
- Backend shall support pluggable ASL providers:
  - word-level
  - seq2seq
  - seq2seq demo/stub

---

## 10. Non-functional requirements

### Performance
- UI should feel responsive during demo use.
- Backend start/stop for ASL pipeline should not require full model reload on every toggle where caching is possible.

### Reliability
- Backend should support local mock-mode startup without external providers.
- Route and event contracts should remain stable during frontend migration.

### Maintainability
- no single 1.7k-line backend entrypoint remaining as the logic center
- frontend and backend docs must be updated with code changes

### Security
- auth verification handled in backend
- user data scoped by authenticated identity when auth enabled
- no secret keys stored in frontend clients

### Accessibility / usability
- captions readable on mobile and desktop
- large touch/click targets
- minimal friction to switch modes and start/stop sessions

---

## 11. Architecture requirements

### Backend ownership
The backend owns:
- ASL inference state
- sentence assembly
- STT orchestration
- translation orchestration
- TTS orchestration
- auth validation
- data persistence

### Frontend ownership
Clients own:
- capture permissions
- media transport setup
- rendering
- saved/history UI
- settings UI

---

## 12. Data model (product level)

Core entities:
- User
- Session
- SessionEvent
- SavedTranscript
- AppSettings

Auth and row-level authorization should be implemented through Supabase-supported session/JWT patterns and Postgres RLS. citeturn113191search1turn113191search5turn113191search12

---

## 13. Success metrics

### Demo / MVP metrics
- one backend running both clients
- successful ASL demo on mobile
- successful ASL demo on web
- successful auth-on demo
- successful auth-off local test
- successful saved transcript flow

### Product quality metrics
- route contract documented
- docs current after refactor
- archived legacy code no longer required for runtime

---

## 14. Risks

1. Existing inference logic is entangled with transport code.
2. Voice transport design may take longer than ASL transport cleanup.
3. Web rewrite may surface hidden backend assumptions from vanilla JS.
4. Supabase auth integration may require careful handling across mobile and web.
5. Seq2seq slot may be demo/stub-only unless a working model becomes available.

---

## 15. MVP release order

1. Backend refactor
2. Mobile stabilization
3. Web React rewrite
4. Documentation lock-in

This sequencing also matches the course’s emphasis on defining scope and MVP clearly before broader polish or expansion. fileciteturn0file23turn0file26
