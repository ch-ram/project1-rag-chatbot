# Stage 1: Build dependencies
FROM python:3.12-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN --mount=type=cache,target=/root/.cache/pip python -m pip install --timeout 120 --retries 10 \
    --prefix=/install \
    -r requirements.txt


# Stage 2: Application runtime
FROM python:3.12-slim AS production

ARG APP_ENV=production

ENV APP_ENV=${APP_ENV} \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

RUN groupadd -r appuser && \
    useradd -r -g appuser -d /app -s /usr/sbin/nologin appuser

WORKDIR /app

# OCR system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python dependencies
COPY --from=builder /install /usr/local

# Copy application source code
COPY --chown=appuser:appuser src/ /app/src/

# Create writable application directories
RUN mkdir -p /app/data/documents \
    /app/data/faiss_index \
    /app/.cache \
    && chown -R appuser:appuser /app

ENV HOME=/app \
    XDG_CACHE_HOME=/app/.cache

# Run as a non-root user
USER appuser

EXPOSE 8000

# Application health check
HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=30s \
    --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Start FastAPI application
CMD ["python", "-m", "uvicorn", "src.api.main:app", \
    "--host", "0.0.0.0", \
    "--port", "8000", \
    "--workers", "1", \
    "--access-log"]