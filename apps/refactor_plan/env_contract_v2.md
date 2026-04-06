# Backend and Client Environment Contract (v2)

## Goal

Allow easy switching between:
- local testing
- demo mode
- production mode

without code edits.

---

## Backend `.env` contract

```env
APP_ENV=local
LOG_LEVEL=INFO

# Auth
AUTH_ENABLED=true
AUTH_REQUIRED=true
AUTH_PROVIDER=supabase
ALLOW_DEMO_USER=true
DEMO_USER_ID=local-demo-user

SUPABASE_URL=
SUPABASE_ANON_KEY=
SUPABASE_SERVICE_ROLE_KEY=
SUPABASE_JWKS_URL=

# ASL
ASL_ENABLED=true
ASL_PROVIDER=word_level
ASL_BOUNDARY_MODE=kinematic
ASL_WORD_MODEL_CONFIG=
ASL_WORD_MODEL_CHECKPOINT=
ASL_SEQ2SEQ_MODEL_PATH=

# STT
STT_ENABLED=true
STT_PROVIDER=mock
STT_REQUIRE_API_KEY=false
GOOGLE_STT_CREDENTIALS_JSON=

# Translation
TRANSLATION_ENABLED=true
TRANSLATION_PROVIDER=mock
TRANSLATION_REQUIRE_API_KEY=false
OLLAMA_URL=http://localhost:11434
GEMINI_API_KEY=

# TTS
TTS_ENABLED=true
TTS_PROVIDER=mock
TTS_REQUIRE_API_KEY=false
GOOGLE_TTS_CREDENTIALS_JSON=

# Legacy migration
ALLOW_LEGACY_ROUTES=true
```

---

## Frontend env contract

### Mobile (Expo)
Use `EXPO_PUBLIC_*` only for safe client-side values:

```env
EXPO_PUBLIC_BACKEND_URL=http://192.168.1.10:8000
EXPO_PUBLIC_AUTH_ENABLED=true
EXPO_PUBLIC_AUTH_REQUIRED=true
EXPO_PUBLIC_SUPABASE_URL=
EXPO_PUBLIC_SUPABASE_ANON_KEY=
EXPO_PUBLIC_ENV_LABEL=local
```

### Web (React JS)
Use Vite envs:

```env
VITE_BACKEND_URL=http://127.0.0.1:8000
VITE_AUTH_ENABLED=true
VITE_AUTH_REQUIRED=true
VITE_SUPABASE_URL=
VITE_SUPABASE_ANON_KEY=
VITE_ENV_LABEL=local
```

---

## Behavioral expectations

### Local no-auth test mode
- `AUTH_ENABLED=false`
- `AUTH_REQUIRED=false`
- providers can be mocked
- useful for UI and contract testing

### Local demo mode
- `AUTH_ENABLED=true`
- `AUTH_REQUIRED=false` or true depending on demo needs
- ASL real provider enabled
- translation/TTS/STT may use mocks or local providers

### Production mode
- auth on
- Supabase configured
- real providers configured
- demo user disabled
- legacy routes disabled once migration is finished
