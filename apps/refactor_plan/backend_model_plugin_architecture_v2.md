# Backend ASL Model Plugin Architecture (v2)

## Goal

Design the backend so it can support:
- the current word-level ASL model
- a future seq2seq ASL model
- a demo/stub provider for showcase mode

without changing the frontend contract.

---

## Core idea

The frontend should never care whether backend inference comes from:
- segmented word classification
- seq2seq sign-to-text generation
- a stub/demo provider

The frontend only receives normalized events.

---

## Provider interface

```python
class ASLProvider(Protocol):
    provider_name: str
    mode: str  # "word_level" | "seq2seq" | "demo"

    async def start_session(self, session_id: str, settings: dict) -> None: ...
    async def push_frame(self, session_id: str, frame: np.ndarray, ts_ms: int) -> list[dict]: ...
    async def flush(self, session_id: str) -> list[dict]: ...
    async def reset(self, session_id: str) -> None: ...
    async def stop_session(self, session_id: str) -> None: ...
    def health(self) -> dict: ...
```

Each call returns normalized event objects.

---

## Normalized event schema

```json
{
  "type": "caption.partial | caption.final | translation.partial | translation.final | status | debug | error",
  "source": "asl",
  "provider": "word_level | seq2seq | demo",
  "session_id": "...",
  "text": "...",
  "gloss": "...",
  "confidence": 0.0,
  "meta": {}
}
```

This is what mobile and web consume.

---

## Provider 1 — Word-level ASL provider

### Purpose
Use the current classifier-based model with sign boundary detection.

### Internal flow
- ingest frames
- extract landmarks / features
- compute motion and kinematic cues
- detect sign boundaries
- classify isolated sign segment
- append glosses into sentence assembler
- emit partial/final caption events
- optionally call translation provider

### Why keep this first-class
This is the current real model path and the only proven MVP inference path right now.

### Boundary recommendation
Use kinematic / motion-driven boundary detection rather than pushing segmentation burden into the UI.

---

## Provider 2 — Seq2Seq ASL provider

### Purpose
Future plug-in when a working continuous sign-to-text model exists.

### Internal flow
- buffer frame windows or streaming chunks
- run seq2seq inference
- emit partial and final text events directly
- optionally also emit latent gloss/debug info if available

### Contract requirement
Even though it may not use glosses internally, it must still emit the same normalized event types so the frontend does not change.

---

## Provider 3 — Seq2Seq demo/stub provider

### Purpose
Showcase architecture extensibility even before a production seq2seq model is ready.

### Allowed behavior
- deterministic scripted provider
- canned responses
- or mock provider clearly marked as demo mode

### Rule
It must be labeled as demo/stub in configuration and logs.
Do not pretend it is a production model.

---

## Model router

Create a router service:

```python
class ASLModelRouter:
    def __init__(self, settings):
        self.active_provider = ...
```

Select by env:

```env
ASL_PROVIDER=word_level
# or
ASL_PROVIDER=seq2seq
# or
ASL_PROVIDER=seq2seq_stub
```

Optional per-session override can exist for demos if needed.

---

## Translation handling

### Word-level provider
Usually emits glosses first, then translated English.

### Seq2Seq provider
May emit English directly.

To keep frontend contract stable:
- `caption.*` events are always the display text path
- `gloss` is optional metadata
- `translation.*` remains available if a secondary translation stage exists

---

## Showcase-friendly design

To impress reviewers and recruiters, expose this in backend docs and health output:
- active provider
- available providers
- whether provider is real or stub
- provider health
- provider mode

Example health response:

```json
{
  "asl": {
    "active_provider": "word_level",
    "available_providers": ["word_level", "seq2seq_stub"],
    "provider_health": {
      "word_level": "ready",
      "seq2seq_stub": "ready"
    }
  }
}
```

---

## Mermaid diagram

```mermaid
flowchart LR
  A[Client video frames] --> B[ASL Session Runtime]
  B --> C{ASLModelRouter}
  C --> D[WordLevelASLProvider]
  C --> E[Seq2SeqASLProvider]
  C --> F[Seq2SeqStubProvider]
  D --> G[Normalized caption events]
  E --> G
  F --> G
  G --> H[SSE / WS event stream]
  H --> I[Mobile App]
  H --> J[React Web App]
```
