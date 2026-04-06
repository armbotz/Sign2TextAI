# Sign2TextAI Documentation Governance (v2)

## Objective

Keep docs small, current, and useful for both humans and AI agents.

The repo should not rely on one giant stale README.
Instead, it should use layered documentation.

---

## Documentation layers

### 1. PRD
Update the PRD only when one of these changes:
- target audience
- user problem / opportunity
- product scope
- user-facing features
- success metrics / KPIs
- roadmap or release scope
- major stakeholder expectations

Do **not** update PRD for purely internal refactors that do not change product behavior.

### 2. Technical architecture docs
Update technical docs when one of these changes:
- backend route contract
- event schema
- auth flow
- database schema
- provider/plugin architecture
- client/backend data flow
- deployment topology

### 3. Folder README files
Every major active folder should have a short README:
- what is here
- what is the entrypoint
- what not to edit casually
- where the real contract is documented

Target folders:
- `backend/`
- `backend/app/`
- `mobile/`
- `web/`
- `docs/`

### 4. AI context files
Each major active package should have a short `AI_CONTEXT.md` or section inside README with:
- module purpose
- key files
- invariants
- common pitfalls
- how to test changes safely

Keep these concise. They are for retrieval, not essays.

### 5. ADRs (Architecture Decision Records)
Create one ADR whenever a non-trivial structural choice is made.

Examples:
- choosing Supabase auth
- archiving `web/backend`
- adopting provider/plugin architecture for ASL inference
- choosing WebRTC vs WebSocket for a media path

Format:
- Context
- Decision
- Alternatives considered
- Consequences

---

## Required doc updates by change type

### New backend route
Must update:
- `docs/backend_api_contract.md`
- backend README or route-group README
- test matrix if externally callable

### Changed event payload
Must update:
- `docs/realtime_event_contract.md`
- mobile README / AI context if consumed there
- web README / AI context if consumed there

### New auth behavior
Must update:
- PRD if user-facing auth behavior changed
- `docs/auth_flow.md`
- `.env.example`
- Supabase schema / policies docs if relevant

### New data table or schema change
Must update:
- `docs/data_model.md`
- migration file comments
- RLS policy docs

### New model provider
Must update:
- `docs/asl_model_architecture.md`
- backend health docs
- `.env.example`
- ADR if it changes system behavior materially

### Frontend UX change
Must update:
- PRD if user-facing behavior changed
- screen/component README or AI context
- screenshots / diagrams if major flow changed

---

## Minimal required docs set for this repo

```text
docs/
  PRD.md
  backend_api_contract.md
  realtime_event_contract.md
  auth_flow.md
  data_model.md
  asl_model_architecture.md
  test_matrix.md
  adr/
```

---

## Documentation quality rules

1. Keep docs **source-of-truth oriented**.
2. Prefer **one canonical doc per concern**.
3. Do not duplicate the same route contract in many files.
4. Use diagrams only for flows that matter.
5. Every doc must say:
   - owner area
   - last updated for what change
6. If code changes and docs are not updated, the task is not done.

---

## Pull request / task completion rule

A task is incomplete unless:
- code works
- tests pass
- docs affected by that change are updated

Add this rule to team workflow and Antigravity prompts.
