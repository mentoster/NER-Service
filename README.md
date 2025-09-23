# Pyaterochka NER Service (MVP)

Quickstart

Prerequisites

- Python >= 3.11
- pip

Install (editable + dev)

pip install -e .[dev]

Environment

Copy example env and edit values:

cp .env.example .env

Run dev server

uvicorn app.api.main:create_app --reload --port ${PORT:-8080}

Run tests

pip install -e .[dev]  # if not already installed
pytest -q

Project layout (important files)

- [`pyproject.toml`](pyproject.toml:1)
- [`.env.example`](.env.example:1)
- [`app/api/main.py`](app/api/main.py:1)
- [`app/core/settings.py`](app/core/settings.py:1)
- [`app/core/logging.py`](app/core/logging.py:1)
- [`tests/test_health.py`](tests/test_health.py:1)

Notes

- This repository contains a backend-only MVP scaffold. Model loading and admin endpoints are intentionally out of scope for this task.
- For development, edit `.env` values and restart uvicorn.

- Project structure blueprint: [`Project_Folders_Structure_Blueprint.md`](Project_Folders_Structure_Blueprint.md)


## Docker: build, run and healthcheck

Files: [`Dockerfile`](Dockerfile:1), [`.dockerignore`](.dockerignore:1), [`.env.example`](.env.example:1)

[`bash`](README.md:1)
```bash
# Build the image (from repo root)
docker build -t pyaterochka-ner:latest .
```

[`bash`](README.md:1)
```bash
# Run container, mount host models directory into container, and set MODEL_STORAGE_PATH
docker run --rm -p 8080:8080 \
  -v /host/models:/app/models \
  -e MODEL_STORAGE_PATH=/app/models \
  -e PORT=8080 \
  -e WORKERS=1 \
  pyaterochka-ner:latest
```

Notes:
- Do NOT bake model weights into the image — mount them at runtime via `MODEL_STORAGE_PATH` (example above uses `/app/models`).
- Tune `WORKERS` for production: set to the number of CPU cores (e.g., `$(nproc)`) or `1` for single-worker debug mode. For CPU-bound model backends, try `WORKERS=1` and adjust by profiling.

Healthcheck
- The image exposes a Docker HEALTHCHECK that probes:
  - Primary: `/health/liveness`
  - Fallback: `/api/health`
- Inspect health status with:
[`bash`](README.md:1)
```bash
docker inspect --format='{{json .State.Health}}' <container-id-or-name>
```

Quick smoke tests (after container is running or running locally for development):
[`bash`](README.md:1)
```bash
# Check OpenAPI (should return JSON)
curl -fsS http://localhost:8080/openapi.json | jq '.'

# Liveness endpoint (preferred)
curl -fsS http://localhost:8080/health/liveness

# Public health (readiness)
curl -fsS http://localhost:8080/health
```

Reproducible builds
- The `Dockerfile` accepts build args (e.g., `--build-arg PYTHON_VERSION=3.11-slim --build-arg PIP_EXTRA_INDEX_URL=...`) to pin python and supply private indices if needed.

Security & runtime recommendations
- Run containers with a non-root user (image already creates `appuser`).
- Keep `ENABLE_OPENAPI_UI=false` in production to avoid exposing interactive docs in public deployments.
- Ensure `ADMIN_API_KEY` is set in production via environment or secret mechanism.
