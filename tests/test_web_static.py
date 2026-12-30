import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "apps" / "web"
API_SERVER = REPO_ROOT / "apps" / "backend" / "api_server.py"
DOCKERFILE = REPO_ROOT / "apps" / "backend" / "Dockerfile"


def test_index_html_tablet_and_same_origin():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    # Must not hardcode localhost backend in meta or body data attribute
    assert 'content="http://127.0.0.1:8000"' not in html
    assert 'data-backend-base="http://127.0.0.1:8000"' not in html
    # Must auto-detect same-origin for tablets/phones/desktops
    assert "window.location.origin" in html
    # Tablet / iPadOS Safari PWA & inline video requirements
    assert "viewport-fit=cover" in html
    assert 'name="apple-mobile-web-app-capable"' in html
    assert 'rel="manifest" href="manifest.json"' in html
    assert "playsinline" in html
    assert "webkit-playsinline" in html


def test_manifest_json_valid_pwa():
    manifest_path = WEB_DIR / "manifest.json"
    assert manifest_path.is_file()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["start_url"] == "/"
    assert data["display"] == "standalone"
    assert data["short_name"] == "Sign2Text"


def test_api_server_mounts_static_web_after_api_routes():
    src = API_SERVER.read_text(encoding="utf-8")
    assert "from fastapi.staticfiles import StaticFiles" in src
    assert 'app.mount("/", StaticFiles(directory=str(_WEB_DIR), html=True), name="web")' in src
    # Root JSON handler must live at /api so it does not shadow / serving index.html
    assert '@app.get("/")' not in src
    assert '@app.get("/api")' in src
    # Static mount must appear AFTER core API routes so it never shadows them
    mount_pos = src.index('app.mount("/"')
    for route in ['@app.get("/api")', '@app.get("/health")', '@app.get("/status")', '@app.post("/offer")', '@app.get("/stream")']:
        assert route in src
        assert src.index(route) < mount_pos, f"{route} must be registered before static mount"


def test_dockerfile_copies_web_ui():
    df = DOCKERFILE.read_text(encoding="utf-8")
    assert "COPY apps/web/ ./apps/web/" in df
