import json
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
    s.ENABLE_REGEX_FALLBACK = True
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
        assert body["runtime_ready"] is True
        # model_id and uptime present and sane
        assert "model_id" in body
        assert "backend" in body
        assert isinstance(body["uptime_s"], (int, float))
        assert body["uptime_s"] >= 0.0
        assert body["details"] is None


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

@pytest.mark.asyncio
@pytest.mark.runtime_integration
async def test_startup_triggers_model_activation(settings, monkeypatch, tmp_path):
    original_default = settings.DEFAULT_MODEL_ID
    original_storage = settings.MODEL_STORAGE_PATH
    settings.DEFAULT_MODEL_ID = 'bio-default'
    settings.MODEL_STORAGE_PATH = str(tmp_path)

    model_dir = tmp_path / 'bio-default'
    version_dir = model_dir / 'v1'
    version_dir.mkdir(parents=True, exist_ok=True)
    # Provide minimal manifest/labels expected by startup loader
    (version_dir / 'manifest.json').write_text(json.dumps({'backend': 'onnx'}), encoding='utf-8')
    (version_dir / 'labels.json').write_text(
        json.dumps([
            'B-TYPE', 'I-TYPE', 'B-BRAND', 'I-BRAND',
            'B-VOLUME', 'I-VOLUME', 'B-PERCENT', 'I-PERCENT'
        ]),
        encoding='utf-8',
    )
    # Pointer may be text file to support filesystems without symlink support
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / 'current').write_text(str(version_dir), encoding='utf-8')

    activation_calls = []

    def fake_activate(model_id, version_dir, backend, labels):
        activation_calls.append({
            'model_id': model_id,
            'version_dir': version_dir,
            'backend': backend,
            'labels': list(labels),
        })
        return {'accepted': True, 'state': 'warming'}

    async def fake_wait(model_id, timeout):
        return {'state': 'ready', 'model_id': model_id, 'errors': []}

    monkeypatch.setattr(runtime_manager, 'activate_model', fake_activate)
    monkeypatch.setattr(runtime_manager, 'wait_for_activation', fake_wait)

    try:
        app = create_app(settings)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            await client.get("/health")
    finally:
        settings.DEFAULT_MODEL_ID = original_default
        settings.MODEL_STORAGE_PATH = original_storage

    assert activation_calls, "expected startup to trigger model activation"


@pytest.mark.asyncio
@pytest.mark.runtime_integration
async def test_health_reports_runtime_ready_flag(settings, monkeypatch):
    runtime = FakeRuntime(name="ready", ready=True, model_id="bio-default", backend="onnx")
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: runtime)

    app = create_app(settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["runtime_ready"] is True
    assert body["model_id"] == "bio-default"
    assert body["backend"] == "onnx"

@pytest.mark.asyncio
@pytest.mark.runtime_integration
async def test_startup_missing_model_pointer_records_error(settings, tmp_path):
    original_default = settings.DEFAULT_MODEL_ID
    original_storage = settings.MODEL_STORAGE_PATH
    settings.DEFAULT_MODEL_ID = 'missing-model'
    settings.MODEL_STORAGE_PATH = str(tmp_path)

    try:
        app = create_app(settings)

        activation = getattr(app.state, 'runtime_activation', {})
        assert activation.get('state') == 'failed'
        assert 'current_pointer_missing' in app.state.runtime_activation_errors

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            resp = await client.get("/health")
            assert resp.status_code == 503
            data = resp.json()
            assert 'error' in data
    finally:
        settings.DEFAULT_MODEL_ID = original_default
        settings.MODEL_STORAGE_PATH = original_storage
