# ---------------------------------------------------------------- #
# Stage 1: build the React dashboard
# ---------------------------------------------------------------- #
FROM node:20-slim AS frontend-builder

WORKDIR /build
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

# ---------------------------------------------------------------- #
# Stage 2: Python runtime (CPU torch)
# ---------------------------------------------------------------- #
FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# OpenCV/headless runtime deps (libglib for cv2; ffmpeg for video codecs)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        ffmpeg \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (torch from the CPU index) for layer caching.
COPY requirements.txt ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# Application code
COPY app/ ./app/
COPY ml/ ./ml/
COPY config/ ./config/
COPY migrations/ ./migrations/
COPY alembic.ini pyproject.toml ./

# Frontend static assets
COPY --from=frontend-builder /build/dist ./frontend/dist

# Runtime directories (volumes in compose override these)
RUN mkdir -p data snapshots logs ml/checkpoints

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# Run migrations then start the API (serves the built frontend at /).
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:create_app --factory --host 0.0.0.0 --port ${HUMANSENSE_SERVER__PORT:-8000}"]
