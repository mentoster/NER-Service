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
