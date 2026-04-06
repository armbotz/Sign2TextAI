# Product Requirements Document (PRD)
## Sign2TextAI Platform

## 1. Document control

- **Product name:** Sign2TextAI Platform
- **Version:** Draft 1
- **Scope:** Combined mobile frontend, optional web frontend, backend inference/API platform, auth, and persistence
- **Primary delivery target:** MVP for capstone / course delivery

---

## 2. Product summary

Sign2TextAI is a real-time communication platform designed to reduce communication barriers between ASL users and non-signers in everyday settings such as clinics, classrooms, and routine customer interactions.

The product captures signed input using a device camera, sends frames to a backend inference service, detects and classifies ASL signs, translates them into live captions, and returns the results to the client in real time. The platform also supports authenticated user sessions and persistent transcript history.

### Product thesis
A thin client plus a stateful, inference-centered backend will be more maintainable, more secure, and easier to scale than the current repo’s split-logic approach.

---

## 3. Problem statement

Everyday customer interactions often lack fast and affordable accommodations for Deaf and hard-of-hearing (DHH) people. Human interpreters are expensive, not always available, and impractical for many short or spontaneous interactions. As a result, DHH users and non-signers experience delays, confusion, reduced privacy, and failed communication.

### Product problem to solve
How might we enable fast, private, and reliable two-way communication between ASL users and non-signers during everyday interactions?

---

## 4. Product vision

Provide a real-time ASL-to-caption communication experience that is:
- fast enough to be usable in live interactions
- private enough to avoid unnecessary third-party human interpretation
- simple enough for non-technical users
- structured enough to save, review, and reuse conversations

---

## 5. Users and audience

## Primary users

### 5.1 DHH ASL signer
A user who signs to the camera and wants live caption output for a hearing/non-signing conversation partner.

Needs:
- reliable live captioning
- minimal setup
- low latency
- privacy and confidence that sessions are secure

### 5.2 Non-signing conversation partner
A hearing or non-signing person who needs to understand the signer in real time.

Needs:
- readable captions
- clear session state (recording/paused/stopped)
- confidence that the translation is current and stable

## Secondary users

### 5.3 Student / classroom participant
Uses the product in classroom discussions or office-hours interactions.

### 5.4 Clinic / reception / service desk staff
Uses the product in short service interactions where a full interpreter is unavailable.

### 5.5 Project team / developer / maintainer
Needs a maintainable codebase with clear ownership boundaries and testable modules.

---

## 6. Stakeholders

- DHH end users
- non-signing conversation partners
- instructors / capstone evaluators
- developers maintaining backend/frontend
- operations owners responsible for deployment and keys
- security/privacy reviewers

---

## 7. Goals

## 7.1 Product goals
1. Deliver live ASL-to-English captioning through a clean mobile client.
2. Move inference complexity fully into the backend.
3. Add real authentication and persistent data storage.
4. Preserve transcript history per authenticated user.
5. Make the repo maintainable enough for team-based development.

## 7.2 Engineering goals
1. Replace the current split-backend structure with one canonical backend.
2. Refactor the 1.7k-line API server into modular services/routes.
3. Introduce a clean auth boundary using Supabase.
4. Create AI-efficient documentation so future agent work is less error-prone.

---

## 8. Non-goals (MVP)

These are explicitly out of scope for the MVP unless time remains:
- full bidirectional ASL↔speech conversation orchestration
- polished browser parity with mobile
- production-grade billing/subscriptions
- multi-user collaborative sessions
- advanced admin portal
- multi-language translation beyond English captions
- on-device model inference
- full clinical compliance certification

---

## 9. MVP definition

The MVP includes:

### 9.1 Client
- mobile app as primary supported client
- start / pause / resume / stop session
- camera capture and WebRTC streaming to backend
- live caption display
- transcript save / view history
- sign-in / sign-out using Supabase Auth

### 9.2 Backend
- one canonical FastAPI backend
- authenticated session creation
- frame ingestion via WebRTC
- live inference orchestration
- gloss buffering + sentence boundary handling
- translation service integration
- SSE or equivalent event delivery to client
- persistent transcript/session storage

### 9.3 Data
- user profiles
- translation sessions
- session events
- saved transcripts
- row-level access control

---

## 10. Core product requirements

## 10.1 Functional requirements

### Authentication
FR-1. Users must be able to sign in using Supabase Auth.
FR-2. Authenticated sessions must persist across app restarts where supported.
FR-3. Backend endpoints that expose transcript/session data must require authentication.

### Session lifecycle
FR-4. A user must be able to start a translation session.
FR-5. A user must be able to pause and resume a session.
FR-6. A user must be able to stop a session.
FR-7. Backend must track session status and associate it with the authenticated user.

### Live inference
FR-8. Client must stream camera frames to backend.
FR-9. Backend must own buffering and frame handling.
FR-10. Backend must run signer tracking / feature extraction / sign spotting / classification.
FR-11. Backend must emit live gloss or translation events back to the client.
FR-12. Backend must keep heavy model resources cached across stop/start where safe.

### Translation output
FR-13. Client must display live translation text.
FR-14. Client must be able to clear the current visible transcript.
FR-15. Backend must support sentence-level translation assembly from detected glosses.

### Transcript persistence
FR-16. Users must be able to save a session transcript.
FR-17. Users must be able to list prior saved transcripts.
FR-18. Users must be able to open a saved transcript.
FR-19. Users must be able to delete a saved transcript they own.

### Configuration
FR-20. Client must support configurable backend URL in development environments.
FR-21. Environment-specific secrets must be stored outside client code.

---

## 10.2 Non-functional requirements

### Performance
NFR-1. Live captions should feel responsive enough for short real-world interactions.
NFR-2. Backend restart after stop should reuse cached model state where possible.

### Reliability
NFR-3. If inference stops unexpectedly, backend must emit a machine-readable error state.
NFR-4. Session state must not be silently lost while a user is authenticated.

### Security
NFR-5. Frontend must never expose privileged backend or database credentials.
NFR-6. Users must only be able to access their own stored transcripts and sessions.
NFR-7. Authenticated routes must reject missing or invalid tokens.

### Maintainability
NFR-8. No single backend source file should own routes, transport, orchestration, auth, and translation all at once.
NFR-9. The canonical backend must be modular and testable.
NFR-10. Archived prototype code must be clearly marked and excluded from the active runtime path.

### Accessibility / UX
NFR-11. Captions must remain readable at adjustable font sizes.
NFR-12. Controls must clearly show current session state.

---

## 11. User stories

### Epic A — Authentication & profiles
- As a user, I want to sign in securely so that my sessions and transcripts are tied to my account.
- As a user, I want my saved transcripts to remain available after I close the app.

### Epic B — Live ASL session
- As an ASL signer, I want to start a live session quickly so that I can communicate without setup friction.
- As a conversation partner, I want to see readable live captions so that I can understand signed input in real time.
- As a user, I want the frontend to remain simple while the backend handles inference so that the app is stable across devices.

### Epic C — Transcript history
- As a user, I want to save important conversations so that I can review them later.
- As a user, I want to delete saved transcripts so that I can control my data.

### Epic D — Backend maintainability
- As a developer, I want the backend split by responsibility so that changes to auth, routes, and inference do not collide.
- As a developer, I want a clear repo map so that archived prototypes do not confuse future work.

---

## 12. Solution requirements by layer

## 12.1 Mobile frontend
Responsibilities:
- authenticate user with Supabase
- acquire camera stream
- send frames to backend via WebRTC
- receive translation events
- render captions
- manage local UI state
- show and manage saved transcript history

Must not own:
- sign spotting
- inference state machines
- backend auth logic
- sentence segmentation logic

## 12.2 Backend
Responsibilities:
- verify authentication
- create/manage sessions
- accept streaming input
- buffer frames
- run inference pipeline
- translate aggregated glosses
- emit structured events
- persist sessions/transcripts

## 12.3 Database
Responsibilities:
- user-linked storage of sessions and transcripts
- access control via RLS
- simple analytics / audit trail via session events

---

## 13. Data model

### `profiles`
Stores user-facing metadata linked to auth users.

### `translation_sessions`
Stores session lifecycle state and metadata.

### `session_events`
Stores timestamped event stream for each session.
Examples:
- gloss update
- sentence boundary
- final translation
- stop/reset/error

### `saved_transcripts`
Stores user-owned transcript summaries for history view.

---

## 14. API expectations

### Session control
- `POST /sessions/start`
- `POST /sessions/{id}/pause`
- `POST /sessions/{id}/resume`
- `POST /sessions/{id}/stop`

### Live stream
- `POST /offer`
- `GET /stream?session_id=...`
- `GET /status`

### History
- `GET /sessions`
- `GET /sessions/{id}`
- `POST /sessions/{id}/save`
- `DELETE /saved_transcripts/{id}`

All transcript/session/history endpoints should require auth.

---

## 15. Success metrics

### MVP success metrics
- authenticated user can sign in and start a session
- live captions appear end-to-end in mobile app
- transcript can be saved and reopened later
- backend is split into modules and no longer centered on a 1.7k-line monolith
- archived prototype code is clearly separated

### Engineering health metrics
- no split backend contracts in active runtime
- backend route tests pass
- auth guard tests pass
- repo map / runtime docs stay up to date

---

## 16. Risks

### Risk 1 — Inference coupling to legacy code
The current inference logic depends on large legacy files and may be difficult to modularize.

Mitigation:
- wrap first, rewrite later
- preserve behavior before optimizing structure

### Risk 2 — Web client scope creep
Trying to support web and mobile equally in MVP may slow delivery.

Mitigation:
- declare mobile primary
- defer web parity unless explicitly required

### Risk 3 — Auth migration complexity
Moving from ad-hoc backend auth to Supabase may require route and client contract changes.

Mitigation:
- define one clean auth boundary early
- do not keep dual auth systems alive

### Risk 4 — Privacy expectations
The product deals with potentially sensitive interactions.

Mitigation:
- make persistence explicit
- provide deletion
- avoid unnecessary data retention

---

## 17. Release recommendation

### Recommended release strategy

#### Release 1 — Internal refactor / stable mobile MVP
- canonical backend
- mobile client auth
- session persistence
- transcript history
- docs + diagrams

#### Release 2 — Optional web client parity
- reintroduce browser client only after it targets the same backend/auth contract

---

## 18. Open decisions

1. Is the web frontend in MVP or post-MVP?
2. Is anonymous/local-only mode allowed, or must all persistence require login?
3. Should transcript save happen automatically on stop, or manually by user action only?
4. Should audio/STT remain in scope for MVP, or should MVP be ASL-to-caption only?

---

## 19. Recommended product scope decision

For capstone delivery, the cleanest MVP is:
- **mobile-first**
- **ASL-to-live-caption primary flow**
- **Supabase-backed auth and history**
- **single backend**
- **web client optional**

That scope is large enough to be impressive while still being realistic for a debt-heavy codebase that needs refactoring before feature expansion.

