# AGENTS.md

This file provides guidance to agents when working with code in this repository.

Short project layout:

- `app/` - application package (api/, core/, model/, services/)
- `tests/` - unit and integration tests
- `pyproject.toml` - project metadata & dependencies
- `README.md` - project readme

Dev install: python -m pip install -e .[dev]

Quick venv (recommended):

- Create a local virtual environment (it already exists):
  - Create: `python -m venv .venv` or `python3 -m venv .venv`
  - Activate (bash): `source .venv/bin/activate` (a `.venv/` is already present — activate with this command)
  - Upgrade pip and install dev deps: `python -m pip install -U pip && python -m pip install -e .[dev]`
  - Deactivate: `deactivate`

  Note: this repository already contains a `.venv/` directory. Activate it with the command above. To recreate the venv (for example after removing it), run the create command and reinstall dev deps.

Single-test example: pytest tests/test_public_api.py::test_predict_empty_whitespace_returns_empty (pytest-asyncio plugin required)

Non-obvious gotchas:

- Tests monkeypatch `app/core/settings.py` get_settings; use that seam instead of global state for test overrides.
- Use `app/model/runtime_manager.py:set_runtime_factory()` to inject fake runtimes in tests/dev; don't construct runtimes directly in tests.
- Runtime 'current' link may be a text file fallback on filesystems that disallow symlinks — check `app/model/runtime_manager.py` when reading 'current'.
- Loader prevents path-traversal and persists `validation.json` on failure — do not assume missing manifest means extraction removed the dir; see `app/model/loader.py`.
- HFRuntime defers heavy imports — importing module is cheap but instantiation may require heavy deps (transformers/torch). See `tests/test_hf_runtime.py`.
- Schemas use Pydantic v2 (`model_validate`/`model_dump`) — follow that API in new code: `app/api/schemas.py`.
- App startup imports some routers inside try/except to avoid failing when tests stub settings — be cautious adding imports to `app/api/main.py`.
