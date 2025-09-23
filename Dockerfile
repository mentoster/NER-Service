ARG PYTHON_VERSION=3.11-slim
FROM python:${PYTHON_VERSION} AS builder
ARG PIP_EXTRA_INDEX_URL=
ENV PYTHONUNBUFFERED=1
WORKDIR /app

# Install build deps (kept in builder only)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc libffi-dev libssl-dev \
 && rm -rf /var/lib/apt/lists/*

# Copy minimal files needed to install the package and dependencies
COPY pyproject.toml /app/
COPY app /app/app

# Create virtualenv and install package+deps into it
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --upgrade pip setuptools wheel
# Support optional extra index via build-arg for reproducible builds
RUN if [ -n "$PIP_EXTRA_INDEX_URL" ]; then \
      pip install --no-cache-dir --extra-index-url "$PIP_EXTRA_INDEX_URL" . ; \
    else \
      pip install --no-cache-dir . ; \
    fi

# -------------------------
# Runtime image
# -------------------------
FROM python:${PYTHON_VERSION} AS runtime
ARG APP_USER=appuser
ENV PYTHONUNBUFFERED=1

# Create non-root user
RUN addgroup --system $APP_USER && adduser --system --ingroup $APP_USER --no-create-home $APP_USER

WORKDIR /app

# Copy venv and application code from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY --from=builder /app/app /app/app

# Runtime defaults (override via docker run -e ...)
ENV PORT=8080
ENV WORKERS=1
ENV MODEL_STORAGE_PATH=/app/models

EXPOSE 8080

# Ensure model mount dir exists and is owned by runtime user
RUN mkdir -p /app/models && chown -R $APP_USER:$APP_USER /app /opt/venv

USER appuser

# Lightweight liveness probe (prefer /health/liveness, fallback to /api/health)
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD sh -c 'curl -fsS -o /dev/null "http://127.0.0.1:${PORT}/health/liveness" || curl -fsS -o /dev/null "http://127.0.0.1:${PORT}/api/health"'

# Entrypoint using uvicorn; allow WORKERS/PORT to be overridden at runtime
CMD ["sh","-c","uvicorn app.api.main:app --host 0.0.0.0 --port $PORT --workers $WORKERS"]
