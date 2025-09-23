import time

import pytest
from httpx import AsyncClient, ASGITransport

from app.api.main import create_app
from app.core.settings import get_settings
from app.model.runtime import FakeRuntime
import app.model.runtime_manager as runtime_manager
from app.core import health


@pytest.fixture
def settings():
    s = get_settings()
    # ensure regex fallback enabled for tests by default
    setattr(s, "ENABLE_REGEX_FALLBACK", True)
    return s


@pytest.mark.asyncio
async def test_health_no_runtime_returns_degraded_503(settings, monkeypatch):
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: None)
    app = create_app(settings)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        r = await client.get("/health")
        assert r.status_code == 503
        body = r.json()
        assert "error" in body


@pytest.mark.asyncio
async def test_health_with_ready_runtime_returns_ok_and_uptime(settings, monkeypatch):
    fake_ready = FakeRuntime(name="fake-ready", ready=True, model_id="m1", backend="onnx")
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: fake_ready)
    app = create_app(settings)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        r = await client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        # model_id and uptime present and sane
        assert "model_id" in body
        assert "backend" in body
        assert isinstance(body["uptime_s"], (int, float))
        assert body["uptime_s"] >= 0.0


@pytest.mark.asyncio
async def test_liveness_returns_200(settings):
    """
    Lightweight liveness probe should return 200 and simple payload when the
    event loop is responsive and memory threshold (if any) is not exceeded.
    """
    app = create_app(settings)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        r = await client.get("/health/liveness")
        assert r.status_code == 200
        body = r.json()
        assert body.get("alive") is True


def test_uptime_increases_over_time():
    t1 = health.get_uptime_s()
    time.sleep(0.02)
    t2 = health.get_uptime_s()
    assert t2 > t1
