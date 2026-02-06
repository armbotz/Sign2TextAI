import os
import secrets
import urllib.parse
from typing import Optional, Dict, Any, Set
from urllib.parse import urlparse

import httpx
from fastapi import Request, HTTPException, WebSocket
from fastapi.responses import RedirectResponse, JSONResponse
from google.oauth2 import id_token as google_id_token
from google.auth.transport import requests as google_requests


def _env(name: str, default: Optional[str] = None) -> str:
    v = os.getenv(name, default)
    if not v:
        raise RuntimeError(f"Missing env var: {name}")
    return v


def _allowed_origins() -> Set[str]:
    """
    FRONTEND_ORIGIN can be a single origin like:
      http://127.0.0.1:5500

    Optional:
      ALLOWED_REDIRECT_ORIGINS="http://127.0.0.1:5500,https://your-site.netlify.app"
    """
    base = _env("FRONTEND_ORIGIN", "http://127.0.0.1:5500").strip()
    extra = os.getenv("ALLOWED_REDIRECT_ORIGINS", "").strip()

    origins = {base}
    if extra:
        for o in extra.split(","):
            o = o.strip()
            if o:
                origins.add(o)
    return origins


def _is_safe_redirect(target: str, allowed: Set[str]) -> bool:
    """
    Allow:
    - absolute URLs whose origin is in allowed
    - relative paths like "/dashboard"
    """
    if not target:
        return False

    # relative path
    if target.startswith("/"):
        return True

    try:
        p = urlparse(target)
    except Exception:
        return False

    if not p.scheme or not p.netloc:
        return False

    origin = f"{p.scheme}://{p.netloc}"
    return origin in allowed


def get_user_from_session(request: Request) -> Optional[Dict[str, Any]]:
    return request.session.get("user")


def require_user(request: Request) -> Dict[str, Any]:
    user = get_user_from_session(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


async def ws_require_user(websocket: WebSocket) -> Dict[str, Any]:
    # SessionMiddleware stores session on scope["session"] (works for WebSocket too)
    sess = websocket.scope.get("session", {}) if hasattr(websocket, "scope") else {}
    user = sess.get("user")
    if not user:
        await websocket.close(code=4401)
        return {}
    return user


def mount_google_auth_routes(app):
    GOOGLE_CLIENT_ID = _env("GOOGLE_CLIENT_ID")
    GOOGLE_CLIENT_SECRET = _env("GOOGLE_CLIENT_SECRET")
    GOOGLE_REDIRECT_URI = _env("GOOGLE_REDIRECT_URI")

    allowed = _allowed_origins()
    FRONTEND_ORIGIN = _env("FRONTEND_ORIGIN", "http://127.0.0.1:5500").strip()

    AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
    TOKEN_URL = "https://oauth2.googleapis.com/token"

    @app.get("/auth/login")
    async def auth_login(request: Request, next: Optional[str] = None):
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)

        request.session["oauth_state"] = state
        request.session["oauth_nonce"] = nonce

        redirect_after = next or FRONTEND_ORIGIN
        if not _is_safe_redirect(redirect_after, allowed):
            redirect_after = FRONTEND_ORIGIN
        request.session["post_login_redirect"] = redirect_after

        params = {
            "client_id": GOOGLE_CLIENT_ID,
            "redirect_uri": GOOGLE_REDIRECT_URI,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "nonce": nonce,
            "prompt": "select_account",
        }
        url = AUTH_URL + "?" + urllib.parse.urlencode(params)
        return RedirectResponse(url=url, status_code=302)

    @app.get("/auth/callback")
    async def auth_callback(
        request: Request,
        code: Optional[str] = None,
        state: Optional[str] = None,
        error: Optional[str] = None,
    ):
        if error:
            return JSONResponse({"error": error}, status_code=400)

        if not code or not state:
            return JSONResponse({"error": "Missing code/state"}, status_code=400)

        expected_state = request.session.get("oauth_state")
        if not expected_state or state != expected_state:
            return JSONResponse({"error": "Invalid state"}, status_code=400)

        data = {
            "code": code,
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "redirect_uri": GOOGLE_REDIRECT_URI,
            "grant_type": "authorization_code",
        }

        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.post(TOKEN_URL, data=data)
            if resp.status_code != 200:
                return JSONResponse(
                    {"error": "Token exchange failed", "details": resp.text},
                    status_code=400,
                )
            tok = resp.json()

        raw_id_token = tok.get("id_token")
        if not raw_id_token:
            return JSONResponse({"error": "No id_token returned"}, status_code=400)

        try:
            idinfo = google_id_token.verify_oauth2_token(
                raw_id_token,
                google_requests.Request(),
                GOOGLE_CLIENT_ID,
            )
        except Exception as e:
            return JSONResponse(
                {"error": "Invalid id_token", "details": str(e)},
                status_code=400,
            )

        # Nonce check (important)
        expected_nonce = request.session.get("oauth_nonce")
        token_nonce = idinfo.get("nonce")
        if expected_nonce and token_nonce and token_nonce != expected_nonce:
            return JSONResponse({"error": "Invalid nonce"}, status_code=400)

        user = {
            "sub": idinfo.get("sub"),
            "email": idinfo.get("email"),
            "email_verified": bool(idinfo.get("email_verified", False)),
            "name": idinfo.get("name") or idinfo.get("given_name") or "",
            "picture": idinfo.get("picture") or "",
        }

        request.session.pop("oauth_state", None)
        request.session.pop("oauth_nonce", None)
        request.session["user"] = user

        redirect_to = request.session.get("post_login_redirect") or FRONTEND_ORIGIN
        if not _is_safe_redirect(redirect_to, allowed):
            redirect_to = FRONTEND_ORIGIN

        return RedirectResponse(url=redirect_to, status_code=302)

    @app.get("/auth/me")
    async def auth_me(request: Request):
        user = request.session.get("user")
        if not user:
            raise HTTPException(status_code=401, detail="Not authenticated")
        return user

    @app.post("/auth/logout")
    async def auth_logout(request: Request):
        request.session.clear()
        return JSONResponse({"ok": True})
