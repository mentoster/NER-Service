ARG PYTHON_VERSION=3.11
ARG PIP_VERSION=23.3.1
ARG FASTAPI_VERSION=0.95.2
ARG UVICORN_VERSION=0.22.0
ARG ONNXRT_VERSION=1.14.1
ARG TRANSFORMERS_VERSION=4.30.0
ARG TOKENIZERS_VERSION=0.15.2
ARG ORJSON_VERSION=3.8.10

FROM python:${PYTHON_VERSION}-slim AS builder
ARG PIP_VERSION
RUN apt-get update && apt-get install -y --no-install-recommends build-essential gcc git && rm -rf /var/lib/apt/lists/*
WORKDIR /src

# copy project metadata to allow reproducible installs
COPY pyproject.toml /src/
# Install runtime dependencies into a transferable location to keep final image small.
RUN python -m pip install --upgrade pip=="${PIP_VERSION}" setuptools wheel \
    && python -m pip install --no-cache-dir --target=/opt/app/packages \
    "fastapi==${FASTAPI_VERSION}" "uvicorn[standard]==${UVICORN_VERSION}" \
    "orjson==${ORJSON_VERSION}" "prometheus-client==0.16.0" "aiofiles==23.0.0" "python-dotenv==1.0.0" \
    "pydantic>=2.0,<3" "pydantic-settings>=2.0" "python-multipart>=0.0.6" \
    "onnxruntime==${ONNXRT_VERSION}" "transformers==${TRANSFORMERS_VERSION}" "tokenizers==${TOKENIZERS_VERSION}"
# Copy application source into builder stage so we can copy only needed files later.
COPY . /src/app
RUN mkdir -p /opt/app/src && cp -a /src/app /opt/app/src/app

# --- final runtime image ---
FROM python:${PYTHON_VERSION}-slim AS final
ENV PYTHONUNBUFFERED=1 \
    PORT=8080 \
    MODEL_STORAGE_PATH=/app/models

# Create a non-root user for runtime
RUN groupadd -g 1000 appuser || true && useradd -m -u 1000 -g 1000 appuser || true
RUN mkdir -p /app /app/models

# Copy python packages and application code from builder
COPY --from=builder /opt/app/packages /opt/app/packages
COPY --from=builder /opt/app/src/app /app
RUN chown -R appuser:appuser /app /app/models /opt/app

WORKDIR /app
ENV PYTHONPATH="/opt/app/packages:${PYTHONPATH}"

EXPOSE 8080

# Lightweight HEALTHCHECK using python stdlib (avoids adding curl)
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import sys,urllib.request as u,os; \
try: \
  port=int(os.environ.get('PORT','8080')); \
  r=u.urlopen(f'http://localhost:{port}/health'); \
  sys.exit(0 if r.getcode()==200 else 1) \
except: \
  sys.exit(1)"

# Run as non-root
USER appuser

# Entrypoint: uvicorn serving the ASGI app. Uses env PORT / WORKERS at runtime.
# Note: app module is app.api.main:app (matches repo). Adjust if your entrypoint differs.
CMD ["sh", "-c", "uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers ${WORKERS:-1}"]
