import pytest
from types import SimpleNamespace
from httpx import AsyncClient, ASGITransport

from app.api.main import create_app
from app.core.settings import Settings
from app.model import runtime_manager
from app.model.runtime import FakeRuntime, TokenLabel, Label


@pytest.mark.asyncio
async def test_admin_test_predict_requires_auth(monkeypatch):
    settings = Settings()
    settings.ADMIN_API_KEY = "secret"
    app = create_app(settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        r = await client.post("/api/admin/test-predict", json={"input": "hello"})
        # require_admin should reject unauthenticated requests (401)
        assert r.status_code in (401, 403)


@pytest.mark.asyncio
async def test_admin_test_predict_returns_spans_and_telemetry(monkeypatch):
    # Build a fake runtime that returns token labels for "молоко 1л"
    tokens = [
        TokenLabel(text="молоко", start=0, end=6, label=Label.TYPE),
        TokenLabel(text=" ", start=6, end=7, label=Label.O),
        TokenLabel(text="1л", start=7, end=9, label=Label.VOLUME),
    ]
    fake = FakeRuntime(name="fake-test", tokens=tokens, ready=True, latency_ms=10, model_id="model-xyz", backend="onnx")
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: fake)

    settings = Settings()
    settings.ADMIN_API_KEY = "secret"
    app = create_app(settings)
    headers = {"x-api-key": "secret"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver", headers=headers) as client:
        r = await client.post("/api/admin/test-predict", json={"input": "молоко 1л"})
        assert r.status_code == 200
        j = r.json()
        assert "spans" in j and isinstance(j["spans"], list)
        assert "latency_ms" in j and isinstance(j["latency_ms"], float)
        assert j.get("model_id") == "model-xyz"
        assert j.get("backend") == "onnx"


@pytest.mark.asyncio
async def test_admin_test_predict_debug_includes_debug_info_when_enabled(monkeypatch):
    tokens = [TokenLabel(text="abc", start=0, end=3, label=Label.TYPE)]
    fake = FakeRuntime(name="fake", tokens=tokens, ready=True, latency_ms=0, model_id="m1", backend="onnx")
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: fake)

    settings = Settings()
    settings.ADMIN_API_KEY = "secret"
    app = create_app(settings)
    # Replace app.state.settings with a simple object to allow test-only flags
    app.state.settings = SimpleNamespace(**settings.model_dump())
    app.state.settings.ALLOW_DEBUG_IN_ADMIN = True
    headers = {"x-api-key": "secret"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver", headers=headers) as client:
        r = await client.post("/api/admin/test-predict", json={"input": "abc", "debug": True})
        assert r.status_code == 200
        j = r.json()
        assert "debug" in j and isinstance(j["debug"], dict)


@pytest.mark.asyncio
async def test_admin_test_predict_handles_runtime_timeout_and_returns_504(monkeypatch):
    # Set fake runtime to high latency to trigger timeout
    tokens = [TokenLabel(text="x", start=0, end=1, label=Label.O)]
    fake = FakeRuntime(name="slow", tokens=tokens, ready=True, latency_ms=2000, model_id="m-timeout", backend="onnx")
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: fake)

    settings = Settings()
    settings.ADMIN_API_KEY = "secret"
    app = create_app(settings)
    # Replace app.state.settings so we can set a tiny timeout for the test
    app.state.settings = SimpleNamespace(**settings.model_dump())
    app.state.settings.PREDICT_TIMEOUT_MS = 10
    headers = {"x-api-key": "secret"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver", headers=headers) as client:
        r = await client.post("/api/admin/test-predict", json={"input": "x"})
        assert r.status_code == 504
