# 1. Lean Python base image matching the repo's Python 3.11 .venv
FROM python:3.11-slim

# 2. Container-friendly Python behavior
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# 3. Minimal OS libraries required by OpenCV, MediaPipe, and WebRTC/audio
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# 4. Create a dedicated non-root user (least privilege)
RUN groupadd --system appgroup && useradd --system --gid appgroup --home /app appuser

WORKDIR /app

# 5. Copy ONLY requirements first so Docker caches pip installs across code edits
COPY apps/web/backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 6. Copy backend, static web UI, and model checkpoint helper referenced by api_server.py
COPY apps/backend/ ./apps/backend/
COPY apps/web/ ./apps/web/
COPY tools/kokos_model_code_checkpoint/ ./tools/kokos_model_code_checkpoint/

# 7. Hand ownership to the non-root user and drop root privileges
RUN chown -R appuser:appgroup /app
USER appuser

# 8. Document port & add an automated healthcheck against FastAPI
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/status || exit 1

# 9. Start FastAPI bound to 0.0.0.0 so Docker can forward traffic to it
CMD ["python", "apps/backend/api_server.py", "--host", "0.0.0.0", "--port", "8000"]
