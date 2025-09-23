import asyncio
import json

import pytest
from fastapi import status
from httpx import AsyncClient, ASGITransport

from app.api.main import create_app
from app.core.settings import get_settings
from app.model.types import TokenLabel, Label
from app.model.runtime import FakeRuntime
import app.model.runtime_manager as runtime_manager


@pytest.fixture
def settings():
    s = get_settings()
    # ensure regex fallback enabled for tests by default
    s.ENABLE_REGEX_FALLBACK = True
    return s


@pytest.mark.asyncio
async def test_predict_empty_whitespace_returns_empty(settings):
    app = create_app(settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        r = await client.post("/api/predict", json={"input": "   "})
        assert r.status_code == 200
        assert r.json() == []


@pytest.mark.asyncio
async def test_predict_too_long_returns_413(settings):
    app = create_app(settings)
    # monkeypatch MAX_INPUT_LEN
    old_len = settings.MAX_INPUT_LEN
    settings.MAX_INPUT_LEN = 5
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            r = await client.post("/api/predict", json={"input": "toolong"})
            assert r.status_code == 413
            body = r.json()
            assert "error" in body and "code" in body["error"]
    finally:
        settings.MAX_INPUT_LEN = old_len


@pytest.mark.asyncio
async def test_predict_happy_path_integration(settings, monkeypatch):
    # Build a fake runtime that returns token labels: "молоко 1л" -> TYPE and VOLUME tokens
    tokens = [
        TokenLabel(text="молоко", start=0, end=6, label=Label.TYPE),
        TokenLabel(text=" ", start=6, end=7, label=Label.O),
        TokenLabel(text="1л", start=7, end=9, label=Label.VOLUME),
    ]
    fake = FakeRuntime(name="fake-test", tokens=tokens, ready=True, latency_ms=0, model_id="model-xyz", backend="onnx")
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: fake)

    app = create_app(settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        r = await client.post("/api/predict", json={"input": "молоко 1л"})
        assert r.status_code == 200
        spans = r.json()
        # expect two spans: TYPE and VOLUME
        assert isinstance(spans, list)
        assert any(s["entity"] == "TYPE" for s in spans)
        assert any(s["entity"] == "VOLUME" for s in spans)


@pytest.mark.asyncio
async def test_health_ok_and_degraded(settings, monkeypatch):
    # runtime ready
    fake_ready = FakeRuntime(name="fake-ready", ready=True, model_id="m1", backend="onnx")
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: fake_ready)
    app = create_app(settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        r = await client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"

    # runtime missing / degraded
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: None)
    app2 = create_app(settings)
    async with AsyncClient(transport=ASGITransport(app=app2), base_url="http://testserver") as client:
        r = await client.get("/health")
        assert r.status_code == 503
        body = r.json()
        assert "error" in body
