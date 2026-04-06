# Phase 3 — Web Rewrite in React JS (v2)

## Goal

Replace the current vanilla web app with a React JS web app that:
- matches the mobile visual language
- works on desktop and mobile web
- uses the same backend contract as the mobile app
- does not depend on `web/backend`

---

## Decision

The current `web/` folder should be archived and replaced.

### Why
- it is coupled to a second backend model
- auth assumptions differ from mobile
- the code is large and hard to reason about
- rewriting now is cheaper than continuing to patch it

### What to salvage
From current `web/`, preserve only ideas and assets:
- layout hierarchy from `index.html`
- styling ideas from `style.css`
- control semantics from `app.js`
- caption utility ideas from `captions.js`

Do not keep the current structure as active code.

---

## New stack

Use:
- React JS
- Vite
- React Router only if needed
- plain CSS modules or scoped CSS with extracted design tokens

Do not use `web/backend`.

---

## New structure

```text
web/
  src/
    main.jsx
    App.jsx
    auth/
      supabaseClient.js
      useAuth.js
      AuthGate.jsx
    services/
      apiClient.js
      webrtcClient.js
      eventClient.js
      sessionClient.js
    components/
      AppShell.jsx
      TopBar.jsx
      ModeToggle.jsx
      VideoStage.jsx
      CaptionPanel.jsx
      ControlBar.jsx
      SavedDrawer.jsx
      SettingsPanel.jsx
      AuthMenu.jsx
      StatusBanner.jsx
    styles/
      tokens.css
      app.css
      responsive.css
    pages/
      HomePage.jsx
  public/
  README.md
```

---

## Visual design rules

The web rewrite should mirror the mobile app’s visual language:
- dark background
- glass cards
- rounded controls
- one main video stage
- one caption panel
- consistent icon language

But it must adapt layout:

### Desktop
- split layout: video left, controls/captions right or stacked below depending on width

### Mobile web
- vertically stacked like the mobile app
- large touch targets
- fixed bottom controls if appropriate

---

## Web functionality requirements

The React web app must support:
- login/logout via Supabase
- ASL mode
- voice mode
- translated captions
- TTS playback controls
- session save/clear behavior
- backend settings for local dev if allowed

It must not own translation logic.

---

## Web transport rules

### Auth
Use Supabase auth client in the web app.
Pass backend bearer token on authenticated requests.

### SSE/events
Do not use browser-native `EventSource` if headers are needed.
Use a fetch-based SSE client so Authorization headers can be sent.

### Streaming
Use a `webrtcClient.js` for browser media streaming to backend.
Keep the same conceptual contract as mobile.

---

## Execution steps

### Step 1 — Archive old web code
Move current web code into:
- `archive/web-vanilla-prototype/`
- `archive/web-backend-prototype/` for `web/backend`

### Step 2 — Scaffold new React app
Initialize Vite React JS app in `web/`.

### Step 3 — Extract design tokens
Create reusable tokens from current colors, radii, spacing, and blur style.

### Step 4 — Implement app shell first
Build static shell:
- header
- mode toggle
- video area
- caption panel
- control bar
- auth menu

### Step 5 — Integrate backend services
Add service clients for:
- session start/stop
- auth bearer token injection
- SSE stream
- WebRTC signaling

### Step 6 — Add responsive behavior
Test:
- narrow mobile web widths
- tablet widths
- desktop widths

### Step 7 — Validate feature parity
Confirm web can do:
- ASL mode
- voice mode
- save/clear
- TTS controls
- auth

---

## Stop-and-ask conditions

Stop and ask if:
- the team wants TypeScript instead of React JS before scaffolding begins
- the team wants Next.js instead of Vite
- browser media constraints require a materially different voice transport than mobile

---

## Phase-3 acceptance criteria

- new web app is React JS
- old web app archived
- no dependency on `web/backend`
- same backend contract as mobile
- responsive on desktop and mobile web
