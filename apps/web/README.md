# Web app (local dev)

## Run (no Google OAuth)

### 1) Backend (FastAPI)

Create a file at `apps/web/backend/.env`:

```env
AUTH_REQUIRED=false
FRONTEND_ORIGIN=http://127.0.0.1:5500
SESSION_SECRET=dev_change_me
```

Start the backend:

```powershell
cd C:\GitStuff\Sign2TextAI\apps\web\backend
python -m uvicorn stt_backend:app --host 127.0.0.1 --port 8000 --reload
```

### 2) Frontend (static server)

```powershell
cd C:\GitStuff\Sign2TextAI\apps\web
python -m http.server 5500
```

Open:

`http://127.0.0.1:5500/index.html`

## Run (with Google OAuth)

- Remove `AUTH_REQUIRED=false` (or set it to `true`), then configure:\n  `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and `GOOGLE_REDIRECT_URIS` (or `GOOGLE_REDIRECT_URI`) for the backend.\n
