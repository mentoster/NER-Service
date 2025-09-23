import pytest

from httpx import AsyncClient, ASGITransport

from app.api.main import create_app
from app.core.settings import Settings
import app.model.runtime_manager as runtime_manager
from app.model.runtime import FakeRuntime
from app.model.types import TokenLabel, Label


@pytest.mark.asyncio
async def test_submission_happy_path_streams_csv():
    settings = Settings()
    settings.ADMIN_API_KEY = "secret"
    app = create_app(settings)

    # Simple runtime that returns spans based on input text
    class SimpleFake:
        def __init__(self):
            self.ready = True
            self.model_id = "m-test"
            self.backend = "fake"

        async def predict(self, text: str, _timeout_ms: int):
            if "молоко" in text:
                return [TokenLabel(text="молоко", start=0, end=6, label=Label.B_TYPE)]
            if "йогурт" in text:
                return [TokenLabel(text="йогурт", start=0, end=6, label=Label.B_BRAND)]
            return [TokenLabel(text=text, start=0, end=len(text), label=Label.O)]

    previous_factory = runtime_manager._runtime_factory
    simple_runtime = SimpleFake()
    runtime_manager.set_runtime_factory(lambda *_args, **_kwargs: simple_runtime)
    with runtime_manager._lock:
        prev_runtime = runtime_manager._active_runtime
        prev_model_id = runtime_manager._active_model_id
        prev_backend = runtime_manager._active_backend
        runtime_manager._active_runtime = simple_runtime
        runtime_manager._active_model_id = simple_runtime.model_id
        runtime_manager._active_backend = simple_runtime.backend

    csv_bytes = "id;search_query\n1;молоко 1л\n2;йогурт 0.5л\n".encode("utf-8")
    headers = {"x-api-key": "secret"}
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver", headers=headers) as client:
            r = await client.post("/api/admin/submission", files={"file": ("input.csv", csv_bytes, "text/csv")})
            assert r.status_code == 200
            assert "content-disposition" in {k.lower(): v for k, v in r.headers.items()}
            body = r.content.decode("utf-8")
            # should contain two rows plus header
            assert "1;" in body and "2;" in body
            # predictions should include entity names in BIO format
            assert "B-TYPE" in body and "B-BRAND" in body
    finally:
        runtime_manager.set_runtime_factory(previous_factory)
        with runtime_manager._lock:
            runtime_manager._active_runtime = prev_runtime
            runtime_manager._active_model_id = prev_model_id
            runtime_manager._active_backend = prev_backend


@pytest.mark.asyncio
async def test_submission_invalid_schema_returns_400_and_example():
    settings = Settings()
    settings.ADMIN_API_KEY = "secret"
    app = create_app(settings)

    # CSV missing required 'search_query' header
    csv_bytes = "id;query\n1;foo\n".encode("utf-8")
    headers = {"x-api-key": "secret"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver", headers=headers) as client:
        r = await client.post("/api/admin/submission", files={"file": ("input.csv", csv_bytes, "text/csv")})
        assert r.status_code == 400
        body = r.json()
        envelope = body.get("detail", body)
        assert "error" in envelope
        msg = envelope["error"]["message"]
        assert "example" in msg or "search_query" in msg


@pytest.mark.asyncio
async def test_submission_handles_timeouts_and_records_errors():
    settings = Settings()
    settings.ADMIN_API_KEY = "secret"
    # Set a tiny predict timeout for the app settings used by the route
    settings.PREDICT_TIMEOUT_MS = 5
    app = create_app(settings)

    # Use built-in FakeRuntime with high latency to trigger InferenceTimeout
    slow = FakeRuntime(name="slow", latency_ms=200, ready=True, model_id="m-timeout", backend="fake")
    previous_factory = runtime_manager._runtime_factory
    runtime_manager.set_runtime_factory(lambda *_args, **_kwargs: slow)
    with runtime_manager._lock:
        prev_runtime = runtime_manager._active_runtime
        prev_model_id = runtime_manager._active_model_id
        prev_backend = runtime_manager._active_backend
        runtime_manager._active_runtime = slow
        runtime_manager._active_model_id = slow.model_id
        runtime_manager._active_backend = slow.backend

    csv_bytes = "id;search_query\n1;slow query\n".encode("utf-8")
    headers = {"x-api-key": "secret"}
    # Ensure the app state has the settings instance so route reads the PREDICT_TIMEOUT_MS
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver", headers=headers) as client:
            r = await client.post("/api/admin/submission", files={"file": ("input.csv", csv_bytes, "text/csv")})
            assert r.status_code == 200
            text = r.content.decode("utf-8")
            # The per-row error column should indicate a timeout
            assert "predict_timeout" in text or "inference_failed" in text
    finally:
        runtime_manager.set_runtime_factory(previous_factory)
        with runtime_manager._lock:
            runtime_manager._active_runtime = prev_runtime
            runtime_manager._active_model_id = prev_model_id
            runtime_manager._active_backend = prev_backend


@pytest.mark.asyncio
async def test_submission_requires_admin():
    settings = Settings()
    settings.ADMIN_API_KEY = "secret"
    app = create_app(settings)

    csv_bytes = "id;search_query\n1;молоко\n".encode("utf-8")
    # No auth header provided
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        r = await client.post("/api/admin/submission", files={"file": ("input.csv", csv_bytes, "text/csv")})
        assert r.status_code in (401, 403)
