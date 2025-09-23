import asyncio
import time
import json
from pathlib import Path

import pytest
from httpx import AsyncClient, ASGITransport

from app.api.main import create_app
from app.core.settings import Settings
import app.model.runtime_manager as runtime_manager
from app.model.runtime import FakeRuntime, TokenLabel, Label
from app.core import metrics


@pytest.mark.asyncio
async def test_predict_timeout_increments_metric(monkeypatch):
    """
    Slow async runtime should cause the /api/predict route to return 504 and
    increment errors_total{type="predict_timeout"}.
    """
    # Prepare app with tiny timeout
    settings = Settings()
    settings.PREDICT_TIMEOUT_MS = 10
    app = create_app(settings)
    # Ensure app uses our settings instance (create_app already sets this, but be explicit)
    app.state.settings = settings

    # Slow FakeRuntime: latency_ms large to trigger timeout
    tokens = [TokenLabel(text="x", start=0, end=1, label=Label.O)]
    slow = FakeRuntime(name="slow", tokens=tokens, ready=True, latency_ms=200, model_id="m-timeout", backend="fake")
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: slow)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        r = await client.post("/api/predict", json={"input": "x"})
        assert r.status_code == 504

    # Ensure metrics contains predict_timeout entry (generate_latest_metrics string contains it)
    data = metrics.generate_latest_metrics().decode("utf-8")
    assert 'errors_total{type="predict_timeout"' in data or 'errors_total{type="predict_timeout"}' in data


@pytest.mark.asyncio
async def test_sync_predict_offloaded_keeps_event_loop_responsive(monkeypatch):
    """
    A synchronous (blocking) predict method should be offloaded to a thread and
    not block the event loop. While a long-running prediction is in progress,
    a concurrent /health request should complete quickly.
    """
    settings = Settings()
    # generous timeout to let long job finish
    settings.PREDICT_TIMEOUT_MS = 5000
    app = create_app(settings)
    app.state.settings = settings

    # Create a sync runtime (predict is a normal function) that does CPU work
    class SyncBlockingRuntime:
        def __init__(self):
            self.ready = True
            self.model_id = "sync-block"
            self.backend = "sync"

        def predict(self, text: str, _timeout_ms: int):
            # CPU-bound work (simulate heavy compute)
            s = 0
            for i in range(5_000_00):
                s += i % 5
            # Return a minimal token label list
            return [TokenLabel(text=text, start=0, end=len(text), label=Label.O)]

    sync_rt = SyncBlockingRuntime()
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: sync_rt)

    async def do_slow_predict():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            resp = await client.post("/api/predict", json={"input": "compute"})
            return resp

    async def do_health():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            # health endpoint should be fast even while predict runs
            start = time.perf_counter()
            r = await client.get(settings.HEALTH_LIVENESS_PATH)
            elapsed = time.perf_counter() - start
            return r.status_code, elapsed

    # Run both concurrently and ensure health returns quickly
    pred_task = asyncio.create_task(do_slow_predict())
    # Give predict a small head start to ensure it's running
    await asyncio.sleep(0.01)
    health_status, health_elapsed = await do_health()
    # health should be fast (<< 1s)
    assert health_status == 200
    assert health_elapsed < 0.5

    # Await predict result and ensure success
    pred_resp = await pred_task
    assert pred_resp.status_code == 200
    data = pred_resp.json()
    assert isinstance(data, list)


@pytest.mark.asyncio
async def test_concurrent_predicts_with_slow_runtime_do_not_deadlock(monkeypatch):
    """
    Fire multiple concurrent /api/predict requests when active runtime is slow.
    Ensure all requests complete (200 or 504) and the server does not deadlock.
    """
    settings = Settings()
    settings.PREDICT_TIMEOUT_MS = 100  # small timeout so slow ones time out
    app = create_app(settings)
    app.state.settings = settings

    # Slow runtime that sleeps (async)
    class VerySlowRuntime:
        def __init__(self):
            self.ready = True
            self.model_id = "very-slow"
            self.backend = "fake"

        async def predict(self, text: str, _timeout_ms: int):
            # Sleep longer than timeout to cause timeouts
            await asyncio.sleep(0.5)
            return [TokenLabel(text=text, start=0, end=len(text), label=Label.O)]

    slow = VerySlowRuntime()
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: slow)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        # Launch several concurrent predict requests
        async def call_predict(i):
            r = await client.post("/api/predict", json={"input": f"q{i}"})
            return r.status_code

        tasks = [asyncio.create_task(call_predict(i)) for i in range(12)]
        # Wait with an overall timeout to detect deadlocks in test harness
        done, pending = await asyncio.wait(tasks, timeout=10.0)
        assert len(pending) == 0, "Some requests did not complete (possible deadlock)"
        statuses = [t.result() for t in done]
        # All statuses should be either 200 (if unexpectedly fast) or 504 for timeouts
        for s in statuses:
            assert s in (200, 504)

@pytest.mark.asyncio
@pytest.mark.runtime_integration
async def test_prediction_flow_emits_bio_spans(monkeypatch):
    fixture = json.loads((Path(__file__).parent / 'fixtures' / 'bio_samples.json').read_text())
    sample = fixture[1]

    settings = Settings()
    settings.PREDICT_TIMEOUT_MS = 1000
    app = create_app(settings)
    app.state.settings = settings

    tokens = [
        TokenLabel(text='fresh', start=0, end=5, label='B-TYPE'),
        TokenLabel(text=' ', start=5, end=6, label='O'),
        TokenLabel(text='cow', start=6, end=9, label='I-TYPE'),
        TokenLabel(text=' ', start=9, end=10, label='O'),
        TokenLabel(text='milk', start=10, end=14, label='I-TYPE'),
        TokenLabel(text=' ', start=14, end=15, label='O'),
        TokenLabel(text='2', start=15, end=16, label='B-VOLUME'),
        TokenLabel(text=' ', start=16, end=17, label='O'),
        TokenLabel(text='l', start=17, end=18, label='I-VOLUME'),
        TokenLabel(text=' ', start=18, end=19, label='O'),
        TokenLabel(text='Brand', start=19, end=24, label='B-BRAND'),
        TokenLabel(text=' ', start=24, end=25, label='O'),
        TokenLabel(text='Y', start=25, end=26, label='I-BRAND'),
    ]
    runtime = FakeRuntime(name='bio', tokens=tokens, ready=True, latency_ms=0, model_id='bio-default', backend='onnx')
    monkeypatch.setattr(runtime_manager, 'get_active_runtime', lambda: runtime)

    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://testserver') as client:
        start = time.perf_counter()
        response = await client.post('/api/predict', json={'input': sample['input_text']})
        latency_ms = (time.perf_counter() - start) * 1000.0

    assert latency_ms < 1000, f'prediction exceeded 1000ms: {latency_ms:.2f}ms'
    assert response.status_code == 200
    assert response.json() == sample['expected_entities']

