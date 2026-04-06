# Sign2TextAI Architecture Diagrams (v2)

## 1. Target system overview

```mermaid
flowchart LR
  A[Expo Mobile App] --> D[Unified FastAPI Backend]
  B[React Web App] --> D
  D --> E[ASL Provider Router]
  D --> F[STT Provider]
  D --> G[Translation Provider]
  D --> H[TTS Provider]
  D --> I[Supabase Auth]
  D --> J[Supabase Postgres]
```

## 2. Auth flow

```mermaid
sequenceDiagram
  participant Client as Mobile/Web Client
  participant Supa as Supabase Auth
  participant API as Backend API
  participant DB as Supabase Postgres

  Client->>Supa: Sign in / refresh session
  Supa-->>Client: access token
  Client->>API: Request with Bearer token
  API->>API: Verify JWT / derive user context
  API->>DB: Read/write user-scoped data
  API-->>Client: Protected response / realtime events
```

## 3. ASL realtime flow

```mermaid
flowchart TD
  A[Client camera stream] --> B[Backend realtime session]
  B --> C[Frame ingest]
  C --> D[ASLModelRouter]
  D --> E[WordLevel Provider]
  D --> F[Seq2Seq Provider]
  D --> G[Seq2Seq Stub Provider]
  E --> H[Sentence assembler / translation]
  F --> H
  G --> H
  H --> I[SSE / WS events]
  I --> J[Client caption UI]
```

## 4. Voice flow

```mermaid
flowchart TD
  A[Client microphone stream] --> B[Backend voice session]
  B --> C[STT Provider]
  C --> D[Transcript events]
  D --> E[Translation Provider]
  E --> F[Translated caption events]
  F --> G[TTS Provider optional]
  G --> H[Audio response / playback URL / stream]
  F --> I[Client UI]
```

## 5. Documentation update workflow

```mermaid
flowchart LR
  A[Code change] --> B{What changed?}
  B -->|User-facing scope| C[Update PRD]
  B -->|API/event/auth/data| D[Update technical docs]
  B -->|New architecture choice| E[Add ADR]
  B -->|Module behavior| F[Update README / AI_CONTEXT]
  C --> G[Task complete]
  D --> G
  E --> G
  F --> G
```
