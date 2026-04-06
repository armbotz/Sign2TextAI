# AI-Efficient Documentation Strategy for the App Codebase

## Goal

Document the app codebase in a way that is:
- fast for humans to scan
- cheap for AI agents to load into context
- easy to keep current
- resistant to drift

This strategy is for the **app repo** (`mobile/`, `backend/`, optional `web/`), not the Universal ML repo.

---

## Principles

### 1. One concept per file
Avoid giant “everything docs.”
Each doc should answer one question only.

### 2. Prefer structure over prose
Use:
- short bullets
- tables
- Mermaid diagrams
- file maps
- API schemas

Avoid long narrative text unless it captures product intent.

### 3. Mark code status explicitly
Every major folder and module should be labeled as one of:
- `active`
- `legacy`
- `archived`
- `generated`

This prevents AI from wasting context on dead code.

### 4. Put summaries at the top of files
Every important source file should begin with a compact “AI summary” block.

Example:
```ts
/**
 * AI_SUMMARY
 * Purpose: Thin mobile client for live ASL session capture and event rendering.
 * Key exports: default IndexScreen.
 * Depends on: services/api, services/webrtc, hooks/useSpeechRecognition.
 * Used by: expo-router route /.
 * Side effects: opens SSE connection, starts/stops capture, updates session UI.
 */
```

Python version:
```py
"""
AI_SUMMARY
Purpose: FastAPI routes for inference control.
Key exports: router.
Depends on: inference_orchestrator, auth.
Used by: app.main.
Side effects: starts/stops session runtime.
"""
```

### 5. Keep one source of truth per topic
Only one authoritative document for each of these:
- repo map
- backend runtime flow
- API contract
- auth/data model
- ADRs

No duplicated versions.

### 6. Document boundaries, not implementation trivia
Agents are most helped by:
- purpose
- ownership
- inputs / outputs
- dependencies
- invariants
- side effects
- what not to change

They are not helped by line-by-line explanations of obvious code.

---

## Recommended `docs/` structure

```text
docs/
  00-overview.md
  10-repo-map.md
  20-backend-runtime-flow.md
  30-api-contract.md
  40-auth-and-data-model.md
  50-module-ownership.md
  diagrams/
    current-state.md
    target-auth-flow.md
    target-inference-flow.md
    target-persistence-flow.md
  adr/
    ADR-001-canonical-backend.md
    ADR-002-supabase-auth.md
    ADR-003-mobile-primary-client.md
    ADR-004-thin-frontend.md
```

---

## What goes in each doc

## `docs/00-overview.md`
Maximum 1 page.
Contains:
- product summary
- active frontend(s)
- canonical backend
- auth choice
- storage choice
- top 5 architectural rules

## `docs/10-repo-map.md`
Table format.
Columns:
- path
- status
- purpose
- owner layer
- keep / archive / delete

## `docs/20-backend-runtime-flow.md`
Explain only runtime flow:
- request arrives
- auth check
- session start
- frame ingestion
- inference
- translation
- SSE/event output
- persistence

Include a Mermaid sequence diagram.

## `docs/30-api-contract.md`
Only endpoint and event contracts.
For each route:
- method
- path
- auth required?
- request body
- response body
- side effects
- notes

For SSE/WebSocket events:
- event name
- payload schema
- when emitted

## `docs/40-auth-and-data-model.md`
Only:
- Supabase auth flow
- bearer token expectations
- DB tables
- RLS rules
- service-role constraints

## `docs/50-module-ownership.md`
This is the most AI-useful document.
For each important module, specify:
- responsibility
- allowed imports
- forbidden imports
- inputs / outputs
- typical callers
- test focus

## `docs/adr/*`
Short decision memos.
Template:
- Context
- Decision
- Consequences
- Rejected alternatives

---

## Source-code documentation rules

## For active modules
Add an AI summary block at the top.

Then document only:
- public classes/functions
- key stateful invariants
- lifecycle methods
- concurrency assumptions
- I/O side effects

## For legacy modules
Add a large explicit banner:
- `LEGACY — wrapped, do not extend directly`

## For archived modules
Add a banner:
- `ARCHIVED PROTOTYPE — excluded from canonical runtime`

---

## File-level comment template

Use this exact style for major files:

```text
AI_SUMMARY
Purpose:
Key exports:
Called by:
Depends on:
Owns state:
Side effects:
Do not use for:
```

This is more token-efficient than long prose and much easier for agents to parse.

---

## API documentation style

Prefer machine-friendly examples.

Example:

```json
{
  "event": "translation",
  "data": {
    "session_id": "uuid",
    "text": "Hello, how are you?",
    "glosses": ["HELLO", "HOW", "YOU"],
    "confidence": 0.92,
    "created_at": "2026-04-05T12:34:56Z"
  }
}
```

Include one happy-path example and one error example only.

---

## How to keep docs synchronized

### Rule 1
Any PR that changes runtime behavior must update one of:
- backend runtime flow
- API contract
- auth/data model
- ADR

### Rule 2
If a folder is archived or revived, update `10-repo-map.md` in the same PR.

### Rule 3
If a module changes ownership or responsibility, update `50-module-ownership.md`.

---

## What NOT to document

Do not waste context on:
- repeated setup instructions across multiple docs
- obvious React component markup
- every CSS detail
- every utility helper
- dead prototype code internals

If something is archived, document **why it is archived**, not how every function inside it works.

---

## Best places for diagrams

Use Mermaid inside markdown files.

Prefer:
- flowchart for architecture
- sequence diagram for auth and inference flows
- ER diagram for database

Avoid binary diagram files as the only source of truth.

---

## Final recommendation

For this repo, the highest-value docs are:
1. repo map
2. backend runtime flow
3. API contract
4. auth/data model
5. ADRs

If those five stay current, both humans and AI agents will be able to work much faster with much less context.

