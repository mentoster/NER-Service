# Repository Guidelines

## Project Structure & Module Organization
Core service code lives in `app/`, split into `api/` (FastAPI routers & schemas), `core/` (settings, logging, metrics), `model/` (runtime orchestration), and `services/` (domain logic). Tests mirror this layout under `tests/` with both async and integration coverage. Shared architecture references reside in `Project_Architecture_Blueprint.md` and `Project_Folders_Structure_Blueprint.md`; keep them in sync when adding modules. Use `app/model/runtime_manager.py` for runtime access—never instantiate runtimes directly. Model bundles persist under `models/` at runtime; the symlink-style `current` pointer may be a text file on some filesystems—handle it defensively.

## Build, Test, and Development Commands
Create a virtual environment with `python -m venv .venv && source .venv/bin/activate`, then install tooling via `python -m pip install -U pip && python -m pip install -e .[dev]`. Launch the API locally with `uvicorn app.api.main:create_app --reload --port 8080`. Run the full suite using `pytest`; add `--cov=app` for coverage tracking. Targeted checks such as `pytest tests/test_public_api.py::test_predict_empty_whitespace_returns_empty` verify high-signal paths quickly.

## Coding Style & Naming Conventions
Write Python 3.11 code formatted with `black` (default 88-char lines). Prefer explicit imports and type hints for public interfaces. Name modules and files with lowercase underscores, classes in `PascalCase`, and async test coroutines with `async def test_...`. Use Pydantic v2 helpers (`model_validate`, `model_dump`) and rely on dependency seams like `get_settings()` rather than global state. Keep heavy runtime imports deferred, following existing lazy-loading patterns.

## Testing Guidelines
All new behavior requires pytest coverage; place tests beside the relevant feature area. Async tests must use the `pytest-asyncio` marker. When stubbing configuration, monkeypatch `app/core/settings.py:get_settings`. Inject fake runtimes with `set_runtime_factory()` instead of constructing concrete runtime classes. Preserve loader safeguards by asserting validation artifacts (e.g., `validation.json`) when testing failure flows.

## Commit & Pull Request Guidelines
Follow the existing concise, imperative commit style (`Update loader validation`, `Fix runtime fallback`). Group related changes per commit and include tests when applicable. Pull requests should describe intent, enumerate major changes, call out testing performed, and link tracked issues. Provide screenshots or logs when altering API responses or operational behavior. Confirm CI (GitHub Actions) status before requesting review.

## Security & Configuration Tips
Never commit real API keys or `.env` contents; use `.env.example` for defaults. Validate that admin endpoints remain protected by `X-API-Key`, and document any new configuration flags in the README and environment tables.

## Runtime Activation & BIO Format Notes
- Prediction spans must use BIO tags (`B-`/`I-` prefixes). Prefer the `Label` enum helpers (e.g., `Label.B_TYPE`, `Label.bio_values()`) and avoid legacy plain strings in new code.
- The FastAPI lifespan hook activates a default model when `DEFAULT_MODEL_ID` is configured. Tests that rely on startup should create a temporary `current` pointer (symlink or text file) or monkeypatch `runtime_manager.activate_model` as needed.
- Regex fallback emits BIO labels (`B-VOLUME`, `B-PERCENT`); merge logic in `app/model/postprocess.py` assumes sanitized labels.
