# Sign2TextAI Architecture Diagrams

These are Mermaid diagrams for the current-state audit and the proposed target architecture.

---

## 1. Current-state repo / runtime split

```mermaid
flowchart LR
    subgraph Mobile[mobile/]
        M1[index.tsx]
        M2[services/webrtc.ts]
        M3[saved.tsx]
        M4[settings.tsx]
    end

    subgraph Backend[backend/]
        B1[api_server.py]
        B2[webcam_pro_final.py]
        B3[gemini_test.py]
    end

    subgraph Web[web/]
        W1[index.html]
        W2[app.js]
        W3[googleSttSource.js]
        W4[camera.js]
        W5[captions.js]
        W6[textSource.js]
    end

    subgraph WebBackend[web/backend/]
        WB1[stt_backend.py]
        WB2[auth_google.py]
        WB3[tts_backend.py]
        WB4[translate.py]
        WB5[asl_inference.py]
    end

    M1 --> M2
    M2 -->|/offer, /start, /stop, /stream, /clear| B1
    B1 --> B2

    W2 -->|ASL routes| B1
    W3 -->|/ws/stt| WB1
    W1 -->|/auth/*| WB1
    WB1 --> WB2
    WB1 --> WB3
    WB1 --> WB4
    WB1 --> WB5

    B3 -. archived / test .- B1
    W6 -. unused legacy .- W2
```

### Interpretation
- Mobile is coherent with `backend/api_server.py`.
- Web is split across **two backend contracts**.
- `web/backend/` is a parallel prototype backend and should be archived if one canonical backend is chosen.

---

## 2. Target auth flow (Supabase)

```mermaid
sequenceDiagram
    actor User
    participant Client as Mobile/Web Client
    participant Supabase as Supabase Auth
    participant API as Canonical Backend API
    participant DB as Supabase Postgres

    User->>Client: Open app
    Client->>Supabase: Sign in / restore session
    Supabase-->>Client: Access token + user session

    Client->>API: POST /sessions/start + Bearer token
    API->>API: Validate Supabase JWT
    API->>DB: Create translation_sessions row
    DB-->>API: session_id
    API-->>Client: session started

    Client->>API: Stream frames / control requests with Bearer token
    API->>API: Attach authenticated user context
    API->>DB: Append session events / saved transcript rows
    API-->>Client: SSE / WebSocket / HTTP responses
```

---

## 3. Target ASL inference runtime flow

```mermaid
flowchart LR
    A[Frontend camera capture] --> B[WebRTC frame stream]
    B --> C[Backend frame buffer]
    C --> D[Person tracker]
    D --> E[Feature extractor]
    E --> F[Sign spotter / segmenter]
    F --> G[Classifier]
    G --> H[Gloss buffer]
    H --> I[Sentence boundary detector]
    I --> J[Translation service]
    J --> K[SSE / event stream to frontend]

    G --> L[session_events table]
    J --> L
    K --> M[UI render: live gloss / final translation]
```

### Architectural rule
The frontend should only capture and render. The backend owns:
- buffering
- preprocessing
- spotting
- classification
- translation
- persistence

---

## 4. Target session persistence flow

```mermaid
sequenceDiagram
    participant Client as Mobile/Web Client
    participant API as Backend API
    participant DB as Supabase Postgres

    Client->>API: POST /sessions/start
    API->>DB: insert translation_sessions
    DB-->>API: session_id
    API-->>Client: session_id

    loop During live session
        Client->>API: frame/audio stream
        API->>DB: insert session_events (gloss/translation/status)
        API-->>Client: live events
    end

    Client->>API: POST /sessions/{id}/save
    API->>DB: insert saved_transcripts
    API-->>Client: saved transcript metadata

    Client->>API: GET /sessions
    API->>DB: select user-owned sessions
    DB-->>API: rows
    API-->>Client: history list
```

---

## 5. Target backend module layout

```mermaid
flowchart TD
    A[backend/app/main.py] --> B[api/routes/*]
    A --> C[core/config.py]
    A --> D[core/auth.py]
    A --> E[runtime/state.py]

    B --> F[services/inference_orchestrator.py]
    B --> G[services/event_bus.py]
    B --> H[services/frame_buffer.py]
    B --> I[services/translation_service.py]
    B --> J[services/session_service.py]
    B --> K[services/transcript_service.py]

    F --> L[adapters/legacy_inference_adapter.py]
    L --> M[legacy/webcam_pro_final.py]

    B --> N[schemas/requests.py]
    B --> O[schemas/responses.py]
    B --> P[schemas/events.py]
```

