import asyncio
import base64
import hashlib
import hmac
import json
import os
import queue
import threading
import logging
import secrets
import time
import urllib.parse
from pathlib import Path
from typing import Optional, Tuple, Iterator, List, Dict, Any

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, WebSocket, HTTPException, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware

from google.cloud import speech_v1 as speech
from google.oauth2 import service_account
from google.oauth2 import id_token as google_id_token
from google.auth.transport import requests as google_requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("stt_backend")

# -------------------------
# .env loader (no deps)
# -------------------------
def _load_dotenv_if_present():
    project_root = Path(__file__).resolve().parents[1]
    candidates = [
        project_root / ".env",
        project_root / "backend" / ".env",
    ]

    def _parse_line(line: str):
        line = line.strip()
        if not line or line.startswith("#"):
            return None, None
        if "=" not in line:
            return None, None
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if not k:
            return None, None
        return k, v

    for p in candidates:
        try:
            if p.exists():
                for raw in p.read_text(encoding="utf-8").splitlines():
                    k, v = _parse_line(raw)
                    if k is None:
                        continue
                    os.environ.setdefault(k, v)
        except Exception:
            pass


_load_dotenv_if_present()

app = FastAPI()

try:
    from backend.asl_inference import ASLInferenceService
except Exception:
    from asl_inference import ASLInferenceService

asl_service = ASLInferenceService()

# -------------------------
# Session (cookie-based auth)
# -------------------------
SESSION_SECRET = os.environ.get("SESSION_SECRET", "").strip()
if not SESSION_SECRET:
    SESSION_SECRET = "dev_change_me_please_" + secrets.token_urlsafe(16)
    logger.warning("SESSION_SECRET not set. Using a dev fallback. Set SESSION_SECRET in .env.")

# same_site="lax" is OK for OAuth redirect GET callbacks
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    same_site="lax",
    https_only=False,   # set True in production (https)
)

# -------------------------
# CORS
# -------------------------
cors_env = os.environ.get("CORS_ORIGINS", "*").strip()

if cors_env == "*":
    allow_origins: List[str] = [
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://[::]:5500",
        "http://[::1]:5500",
    ]
    allow_credentials = True
    logger.warning(
        "CORS_ORIGINS='*' is not compatible with cookie auth. "
        "Defaulting to local dev origins. Set CORS_ORIGINS explicitly for production."
    )
else:
    allow_origins = [o.strip() for o in cors_env.split(",") if o.strip()]
    allow_credentials = True

    has_localhost = any("localhost" in o or "127.0.0.1" in o for o in allow_origins)
    if has_localhost:
        for extra in ("http://[::]:5500", "http://[::1]:5500"):
            if extra not in allow_origins:
                allow_origins.append(extra)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Google OAuth (Authorization Code)
# -------------------------
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()

# NEW: allow multiple redirect URIs (comma-separated)
_REDIRECTS_RAW = (os.environ.get("GOOGLE_REDIRECT_URIS", "") or "").strip()
_SINGLE_REDIRECT = (os.environ.get("GOOGLE_REDIRECT_URI", "") or "").strip()

GOOGLE_REDIRECT_URIS: List[str] = []
if _REDIRECTS_RAW:
    GOOGLE_REDIRECT_URIS = [x.strip() for x in _REDIRECTS_RAW.split(",") if x.strip()]
elif _SINGLE_REDIRECT:
    GOOGLE_REDIRECT_URIS = [_SINGLE_REDIRECT]

FRONTEND_ORIGIN = os.environ.get("FRONTEND_ORIGIN", "http://127.0.0.1:5500").strip()

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"

AUTH_REQUIRED = os.environ.get("AUTH_REQUIRED", "true").strip().lower() not in ("0", "false", "no", "off")


def _local_dev_user() -> Dict[str, Any]:
    return {
        "sub": "local-dev",
        "email": "local@example.com",
        "email_verified": True,
        "name": "Local Dev",
        "picture": "",
    }


def _auth_is_configured() -> bool:
    return bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET and GOOGLE_REDIRECT_URIS)


def _require_user_http(request: Request) -> Dict[str, Any]:
    user = request.session.get("user")
    if not user:
        if not AUTH_REQUIRED:
            return _local_dev_user()
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


def _get_user_ws(ws: WebSocket) -> Optional[Dict[str, Any]]:
    sess = ws.scope.get("session") or {}
    user = sess.get("user")
    if not user and not AUTH_REQUIRED:
        return _local_dev_user()
    return user


def _safe_next_url(next_url: Optional[str]) -> str:
    if not next_url:
        return FRONTEND_ORIGIN
    try:
        s = str(next_url).strip()
        if not s:
            return FRONTEND_ORIGIN

        # allow relative paths -> join to FRONTEND_ORIGIN
        u = urllib.parse.urlparse(s)
        if not u.scheme and not u.netloc:
            return urllib.parse.urljoin(FRONTEND_ORIGIN.rstrip("/") + "/", s.lstrip("/"))

        # absolute: allow only if same origin as FRONTEND_ORIGIN
        f = urllib.parse.urlparse(FRONTEND_ORIGIN)
        if u.scheme == f.scheme and u.netloc == f.netloc:
            return s
        return FRONTEND_ORIGIN
    except Exception:
        return FRONTEND_ORIGIN


def _pick_redirect_uri_for_request(request: Request) -> str:
    # Choose redirect URI that matches the request host:port if possible.
    # This prevents localhost vs 127.0.0.1 issues.
    try:
        req_netloc = request.url.netloc  # includes port
    except Exception:
        req_netloc = ""

    if not GOOGLE_REDIRECT_URIS:
        return ""

    for ru in GOOGLE_REDIRECT_URIS:
        try:
            pu = urllib.parse.urlparse(ru)
            if pu.netloc == req_netloc:
                return ru
        except Exception:
            continue

    # fallback to first configured
    return GOOGLE_REDIRECT_URIS[0]


# -------------------------
# OAuth STATE TOKEN (signed, cookieless)
# This fixes "Invalid state (session cookie not present?)"
# -------------------------
def _b64url_encode(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode("utf-8").rstrip("=")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def _state_sig(payload_b64: str) -> str:
    mac = hmac.new(SESSION_SECRET.encode("utf-8"), payload_b64.encode("utf-8"), hashlib.sha256).digest()
    return _b64url_encode(mac)


def _make_state_token(next_url: str, redirect_uri: str) -> Tuple[str, str]:
    nonce = secrets.token_urlsafe(24)
    payload = {
        "ts": int(time.time()),
        "nonce": nonce,
        "next": next_url,
        "ru": redirect_uri,
        "jti": secrets.token_urlsafe(8),
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = _state_sig(payload_b64)
    return f"{payload_b64}.{sig}", nonce


def _parse_state_token(state: str, max_age_sec: int = 15 * 60) -> Optional[Dict[str, Any]]:
    try:
        if not state or "." not in state:
            return None
        payload_b64, sig = state.split(".", 1)
        if not hmac.compare_digest(_state_sig(payload_b64), sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64))
        ts = int(payload.get("ts") or 0)
        if ts <= 0:
            return None
        if abs(int(time.time()) - ts) > max_age_sec:
            return None
        return payload
    except Exception:
        return None


@app.get("/auth/login")
async def auth_login(request: Request, next: Optional[str] = None):
    if not AUTH_REQUIRED:
        raise HTTPException(status_code=400, detail="Auth disabled in local dev")
    if not _auth_is_configured():
        raise HTTPException(status_code=500, detail="Google OAuth not configured in env vars")

    post_login_redirect = _safe_next_url(next)
    redirect_uri = _pick_redirect_uri_for_request(request)
    if not redirect_uri:
        raise HTTPException(status_code=500, detail="No GOOGLE_REDIRECT_URIS configured")

    state_token, nonce = _make_state_token(post_login_redirect, redirect_uri)

    # keep session fields too (nice-to-have), but callback no longer depends on them
    request.session["oauth_state"] = state_token
    request.session["oauth_nonce"] = nonce
    request.session["post_login_redirect"] = post_login_redirect

    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state_token,
        "nonce": nonce,
        "prompt": "select_account",
    }
    url = AUTH_URL + "?" + urllib.parse.urlencode(params)
    return Response(status_code=302, headers={"Location": url})


@app.get("/auth/callback")
async def auth_callback(
    request: Request,
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
):
    if not AUTH_REQUIRED:
        raise HTTPException(status_code=400, detail="Auth disabled in local dev")
    if error:
        raise HTTPException(status_code=400, detail=f"Google OAuth error: {error}")

    if not _auth_is_configured():
        raise HTTPException(status_code=500, detail="Google OAuth not configured in env vars")

    if not code or not state:
        raise HTTPException(status_code=400, detail="Missing code/state")

    # NEW: verify signed state token (does NOT require session cookie)
    payload = _parse_state_token(state)
    if payload:
        expected_nonce = payload.get("nonce") or ""
        redirect_to = _safe_next_url(payload.get("next"))
        redirect_uri = str(payload.get("ru") or "").strip()
        if not redirect_uri:
            # fallback to best guess
            redirect_uri = _pick_redirect_uri_for_request(request)
    else:
        # fallback (older behavior)
        expected_state = request.session.get("oauth_state")
        if not expected_state or state != expected_state:
            raise HTTPException(status_code=400, detail="Invalid state (session cookie not present?)")

        expected_nonce = request.session.get("oauth_nonce") or ""
        redirect_to = _safe_next_url(request.session.get("post_login_redirect"))
        redirect_uri = _pick_redirect_uri_for_request(request)

    if not redirect_uri:
        raise HTTPException(status_code=500, detail="No redirect_uri available for token exchange")

    data = {
        "code": code,
        "client_id": GOOGLE_CLIENT_ID,
        "client_secret": GOOGLE_CLIENT_SECRET,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
    }

    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.post(TOKEN_URL, data=data)
        if resp.status_code != 200:
            raise HTTPException(status_code=400, detail=f"Token exchange failed: {resp.text}")
        tok = resp.json()

    raw_id_token = tok.get("id_token")
    if not raw_id_token:
        raise HTTPException(status_code=400, detail="No id_token returned from Google")

    try:
        idinfo = google_id_token.verify_oauth2_token(
            raw_id_token,
            google_requests.Request(),
            GOOGLE_CLIENT_ID,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid id_token: {e}")

    # Optional nonce check (if present)
    nonce_claim = idinfo.get("nonce")
    if expected_nonce and nonce_claim and nonce_claim != expected_nonce:
        raise HTTPException(status_code=400, detail="Invalid nonce")

    user = {
        "sub": idinfo.get("sub"),
        "email": idinfo.get("email"),
        "email_verified": bool(idinfo.get("email_verified", False)),
        "name": idinfo.get("name") or idinfo.get("given_name") or "",
        "picture": idinfo.get("picture") or "",
    }

    request.session.pop("oauth_state", None)
    request.session.pop("oauth_nonce", None)
    request.session.pop("post_login_redirect", None)
    request.session["user"] = user

    return Response(status_code=302, headers={"Location": redirect_to})


@app.get("/auth/me")
async def auth_me(request: Request):
    user = request.session.get("user")
    if not user:
        if not AUTH_REQUIRED:
            return _local_dev_user()
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


@app.post("/auth/logout")
async def auth_logout(request: Request):
    if not AUTH_REQUIRED:
        return {"ok": True}
    request.session.clear()
    return {"ok": True}


# -------------------------
# Google STT (lazy)
# -------------------------
_speech_client_singleton: Optional[speech.SpeechClient] = None
_speech_creds_source: Optional[str] = None


def _is_service_account_json(path: Path) -> bool:
    try:
        if not path.exists() or not path.is_file():
            return False
        if path.suffix.lower() != ".json":
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        return (data.get("type") == "service_account") and bool(data.get("client_email"))
    except Exception:
        return False


def _resolve_path(p: Path, project_root: Path) -> Path:
    if p.is_absolute():
        return p
    return (project_root / p).resolve()


def _build_speech_client() -> Tuple[speech.SpeechClient, str]:
    global _speech_client_singleton, _speech_creds_source

    if _speech_client_singleton is not None:
        return _speech_client_singleton, (_speech_creds_source or "unknown")

    project_root = Path(__file__).resolve().parents[1]

    env_paths = [
        os.environ.get("GOOGLE_STT_CREDENTIALS"),
        os.environ.get("STT_KEY_PATH"),
        os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"),
        os.environ.get("GOOGLE_TTS_CREDENTIALS"),
        os.environ.get("TTS_KEY_PATH"),
    ]

    candidates: List[Path] = []
    for v in env_paths:
        if v:
            candidates.append(_resolve_path(Path(v), project_root))

    candidates.append(project_root / "keys" / "comp490stt.json")
    candidates.append(project_root / "keys" / "comp490tts.json")

    uniq: List[Path] = []
    seen = set()
    for p in candidates:
        sp = str(p)
        if sp in seen:
            continue
        seen.add(sp)
        uniq.append(p)

    errors: List[str] = []

    for p in uniq:
        try:
            if p.exists():
                if not _is_service_account_json(p):
                    errors.append(f"{p} (not a service_account json)")
                    continue
                creds = service_account.Credentials.from_service_account_file(str(p))
                _speech_client_singleton = speech.SpeechClient(credentials=creds)
                _speech_creds_source = str(p)
                logger.info("STT using credentials: %s", _speech_creds_source)
                return _speech_client_singleton, _speech_creds_source
        except Exception as e:
            errors.append(f"{p} ({type(e).__name__}: {e})")

    try:
        _speech_client_singleton = speech.SpeechClient()
        _speech_creds_source = "ADC"
        logger.info("STT using ADC credentials")
        return _speech_client_singleton, _speech_creds_source
    except Exception as e:
        searched = "\n".join([str(c) for c in uniq if c])
        err_text = "\n".join(errors[-6:])
        raise RuntimeError(
            "Google STT credentials not found / not usable.\n"
            "Put your key here: <project_root>\\keys\\comp490stt.json\n"
            "OR reuse TTS key: <project_root>\\keys\\comp490tts.json\n"
            "OR set GOOGLE_STT_CREDENTIALS / STT_KEY_PATH / GOOGLE_APPLICATION_CREDENTIALS.\n"
            f"Searched:\n{searched}\n"
            f"Notes:\n{err_text}"
        ) from e


# -------------------------
# Azure Translator
# -------------------------
try:
    from backend.translate import AzureTranslator, normalize_lang, ALLOWED_LANGS
except Exception:
    from translate import AzureTranslator, normalize_lang, ALLOWED_LANGS


_translator_singleton: Optional["AzureTranslator"] = None


def _get_translator() -> "AzureTranslator":
    global _translator_singleton
    if _translator_singleton is not None:
        return _translator_singleton
    _translator_singleton = AzureTranslator()
    return _translator_singleton


class TranslateRequest(BaseModel):
    text: str
    from_lang: Optional[str] = None
    to_lang: str
    include_source: bool = True


class ASLTopKItem(BaseModel):
    classId: int
    gloss: str
    confidence: float


class ASLPredictResponse(BaseModel):
    prediction: str
    classId: int
    confidence: float
    topK: List[ASLTopKItem]
    latencyMs: int
    modelVersion: str
    numFrames: int


class ASLPredictFramesRequest(BaseModel):
    frames: List[str]
    top_k: int = 5


# -------------------------
# Plug in TTS router
# -------------------------
try:
    from backend.tts_backend import tts_router, tts_status
except Exception:
    from tts_backend import tts_router, tts_status

app.include_router(tts_router)

# -------------------------
# Root routes
# -------------------------
@app.get("/")
def root():
    return {
        "ok": True,
        "service": "EE NEW STT backend",
        "corsAllowOrigins": allow_origins,
        "endpoints": {
            "health": "/health",
            "asl_health": "/api/asl/health",
            "asl_predict": "/api/asl/predict",
            "asl_predict_frames": "/api/asl/predict_frames",
            "asl_ws": "/ws/asl",
            "auth_login": "/auth/login",
            "auth_callback": "/auth/callback",
            "auth_me": "/auth/me",
            "auth_logout": "/auth/logout",
            "translate": "/api/translate",
            "tts": "/api/tts",
            "stt_ws": "/ws/stt",
            "docs": "/docs",
        },
    }


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    try:
        _, creds_source = _build_speech_client()
        stt_ok = True
    except Exception as e:
        creds_source = str(e)
        stt_ok = False

    azure_ok = bool(os.environ.get("AZURE_TRANSLATOR_KEY"))
    tts_info = tts_status()
    asl_info = asl_service.health()

    return {
        "ok": True,
        "authConfigured": False if not AUTH_REQUIRED else _auth_is_configured(),
        "authRequired": AUTH_REQUIRED,
        "sttConfigured": stt_ok,
        "sttCreds": creds_source,
        "azureConfigured": azure_ok,
        "ttsConfigured": bool(tts_info.get("configured")),
        "ttsCreds": tts_info.get("creds"),
        "aslEnabled": bool(asl_info.get("enabled")),
        "aslReady": bool(asl_info.get("ready")),
        "aslError": asl_info.get("error"),
    }


@app.post("/api/translate")
async def api_translate(req: TranslateRequest, request: Request):
    _require_user_http(request)

    to_norm = normalize_lang(req.to_lang)
    from_norm = normalize_lang(req.from_lang) if req.from_lang else None

    if not to_norm:
        raise HTTPException(status_code=400, detail="Missing to_lang")
    if to_norm not in ALLOWED_LANGS:
        raise HTTPException(status_code=400, detail=f"Unsupported to_lang: {to_norm}")
    if from_norm and from_norm not in ALLOWED_LANGS:
        raise HTTPException(status_code=400, detail=f"Unsupported from_lang: {from_norm}")

    text = (req.text or "").strip()

    if from_norm and from_norm == to_norm:
        return {
            "translatedText": text,
            "to": to_norm,
            "from": from_norm,
            "sourceText": text if req.include_source else None,
        }

    try:
        translator = _get_translator()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Azure Translator not configured: {e}")

    try:
        result = await translator.translate(text, to_lang=to_norm, from_lang=from_norm)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translate failed: {e}")

    return {
        "translatedText": (result.get("translatedText") or "").strip(),
        "to": result.get("to", to_norm),
        "from": result.get("from", from_norm),
        "sourceText": result.get("sourceText") if req.include_source else None,
    }


@app.get("/api/asl/health")
def asl_health():
    return asl_service.health()


@app.post("/api/asl/predict", response_model=ASLPredictResponse)
async def api_asl_predict(
    request: Request,
    file: UploadFile = File(...),
    top_k: int = Form(5),
):
    _require_user_http(request)
    try:
        blob = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Unable to read upload: {e}")
    if not blob:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        result = asl_service.predict_media_bytes(
            blob,
            content_type=(file.content_type or ""),
            top_k=top_k,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("ASL prediction failed")
        raise HTTPException(status_code=500, detail=f"ASL prediction failed: {e}")
    return result


@app.post("/api/asl/predict_frames", response_model=ASLPredictResponse)
async def api_asl_predict_frames(req: ASLPredictFramesRequest, request: Request):
    _require_user_http(request)
    ok, err = asl_service.ensure_loaded()
    if not ok:
        raise HTTPException(status_code=503, detail=err or "ASL service not loaded")
    if not req.frames:
        raise HTTPException(status_code=400, detail="frames is required")

    decoded: List[np.ndarray] = []
    for raw in req.frames:
        frame = asl_service.decode_base64_image(str(raw or ""))
        if frame is None:
            continue
        decoded.append(frame)

    if not decoded:
        raise HTTPException(status_code=400, detail="No valid decodable frames")

    started = time.time()
    try:
        result = asl_service.predict_frames(decoded, top_k=req.top_k)
        result["latencyMs"] = int((time.time() - started) * 1000)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("ASL frame prediction failed")
        raise HTTPException(status_code=500, detail=f"ASL frame prediction failed: {e}")
    return result


@app.websocket("/ws/asl")
async def ws_asl(ws: WebSocket):
    user = _get_user_ws(ws)
    if not user:
        await ws.close(code=4401)
        return

    await ws.accept()
    ok, err = asl_service.ensure_loaded()
    if not ok:
        await ws.send_text(json.dumps({"type": "error", "text": err or "ASL service not loaded"}))
        await ws.close(code=1011)
        return

    frame_buffer: List[np.ndarray] = []
    cfg = {"windowFrames": 24, "strideFrames": 8, "topK": 3}
    chunk_counter = 0

    async def send(obj: Dict[str, Any]):
        try:
            await ws.send_text(json.dumps(obj))
        except Exception:
            pass

    async def emit_prediction(msg_type: str, frames: List[np.ndarray]):
        if not frames:
            return
        try:
            pred = asl_service.predict_frames(frames, top_k=int(cfg.get("topK", 3)))
            await send({
                "type": msg_type,
                "text": pred.get("prediction"),
                "confidence": pred.get("confidence"),
                "topK": pred.get("topK", []),
                "numFrames": pred.get("numFrames"),
            })
        except Exception as e:
            await send({"type": "error", "text": str(e)})

    try:
        await send({"type": "status", "text": "ASL stream ready"})
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            data_bytes = msg.get("bytes")
            data_text = msg.get("text")
            if data_text is not None:
                try:
                    obj = json.loads(data_text)
                except Exception:
                    continue
                m_type = str(obj.get("type") or "").lower()

                if m_type == "config":
                    try:
                        cfg["windowFrames"] = int(obj.get("windowFrames", cfg["windowFrames"]))
                        cfg["strideFrames"] = int(obj.get("strideFrames", cfg["strideFrames"]))
                        cfg["topK"] = int(obj.get("topK", cfg["topK"]))
                    except Exception:
                        pass
                    await send({"type": "status", "text": "ASL config applied", **cfg})
                    continue

                if m_type == "chunk":
                    image_b64 = obj.get("image") or obj.get("frame")
                    frame = asl_service.decode_base64_image(str(image_b64 or ""))
                    if frame is None:
                        await send({"type": "error", "text": "Invalid frame payload"})
                        continue
                    frame_buffer.append(frame)
                    chunk_counter += 1

                elif m_type == "stop":
                    await emit_prediction("final", frame_buffer)
                    await send({"type": "status", "text": "ASL stream stopping"})
                    break
                else:
                    continue

            elif data_bytes is not None:
                arr = np.frombuffer(data_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    await send({"type": "error", "text": "Invalid binary frame"})
                    continue
                frame_buffer.append(frame)
                chunk_counter += 1

            if (
                frame_buffer
                and len(frame_buffer) >= max(2, int(cfg["windowFrames"]))
                and chunk_counter % max(1, int(cfg["strideFrames"])) == 0
            ):
                window = frame_buffer[-int(cfg["windowFrames"]):]
                await emit_prediction("interim", window)

    except Exception as e:
        logger.exception("ASL websocket failed")
        try:
            await send({"type": "error", "text": str(e)})
        except Exception:
            pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


@app.websocket("/ws/stt")
async def ws_stt(ws: WebSocket):
    user = _get_user_ws(ws)
    if not user:
        await ws.close(code=4401)
        return

    await ws.accept()

    audio_q: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=80)
    loop = asyncio.get_running_loop()

    configured = False
    stopped = False

    async def send(obj):
        try:
            await ws.send_text(json.dumps(obj))
        except Exception:
            pass

    def audio_only_generator() -> Iterator[speech.StreamingRecognizeRequest]:
        while True:
            chunk = audio_q.get()
            if chunk is None:
                break
            yield speech.StreamingRecognizeRequest(audio_content=chunk)

    def config_first_generator(streaming_config: speech.StreamingRecognitionConfig) -> Iterator[speech.StreamingRecognizeRequest]:
        yield speech.StreamingRecognizeRequest(streaming_config=streaming_config)
        yield from audio_only_generator()

    def worker(streaming_config: speech.StreamingRecognitionConfig):
        try:
            stt_client, _ = _build_speech_client()

            try:
                responses = stt_client.streaming_recognize(streaming_config, audio_only_generator())
                logger.info("STT streaming_recognize mode: (config, requests)")
            except TypeError:
                try:
                    responses = stt_client.streaming_recognize(config=streaming_config, requests=audio_only_generator())
                    logger.info("STT streaming_recognize mode: (config=..., requests=...)")
                except TypeError:
                    responses = stt_client.streaming_recognize(requests=config_first_generator(streaming_config))
                    logger.info("STT streaming_recognize mode: (requests=config-first)")

            for resp in responses:
                for result in resp.results:
                    if not result.alternatives:
                        continue
                    txt = (result.alternatives[0].transcript or "").strip()
                    if not txt:
                        continue
                    msg = {"type": "final" if result.is_final else "interim", "text": txt}
                    asyncio.run_coroutine_threadsafe(send(msg), loop)

        except Exception as e:
            logger.exception("STT worker error")
            asyncio.run_coroutine_threadsafe(send({"type": "error", "text": str(e)}), loop)

    worker_thread: Optional[threading.Thread] = None

    try:
        while True:
            msg = await ws.receive()

            if msg.get("type") == "websocket.disconnect":
                break

            if msg.get("text") is not None:
                try:
                    obj = json.loads(msg["text"])
                except Exception:
                    continue

                if obj.get("type") == "config" and not configured:
                    configured = True

                    lang = obj.get("lang") or obj.get("languageCode") or obj.get("fromLang") or "en-US"
                    sample_rate = obj.get("sampleRate") or obj.get("sample_rate") or obj.get("sampleRateHz") or 16000
                    try:
                        sample_rate = int(sample_rate)
                    except Exception:
                        sample_rate = 16000

                    enc_str = (obj.get("encoding") or "LINEAR16").upper()
                    enc = speech.RecognitionConfig.AudioEncoding.LINEAR16
                    if hasattr(speech.RecognitionConfig.AudioEncoding, enc_str):
                        enc = getattr(speech.RecognitionConfig.AudioEncoding, enc_str)

                    config = speech.RecognitionConfig(
                        encoding=enc,
                        sample_rate_hertz=sample_rate,
                        language_code=lang,
                        enable_automatic_punctuation=True,
                    )
                    streaming_config = speech.StreamingRecognitionConfig(
                        config=config,
                        interim_results=True,
                    )

                    worker_thread = threading.Thread(target=worker, args=(streaming_config,), daemon=True)
                    worker_thread.start()

                    await send({
                        "type": "status",
                        "text": "STT stream started",
                        "lang": lang,
                        "sampleRate": sample_rate,
                        "encoding": str(enc),
                    })
                    continue

                if obj.get("type") == "stop":
                    stopped = True
                    try:
                        audio_q.put_nowait(None)
                    except Exception:
                        pass
                    await send({"type": "status", "text": "STT stream stopping"})
                    break

                continue

            data = msg.get("bytes")
            if data and configured and not stopped:
                try:
                    audio_q.put_nowait(data)
                except queue.Full:
                    pass

    finally:
        try:
            audio_q.put_nowait(None)
        except Exception:
            pass
        try:
            await ws.close()
        except Exception:
            pass
