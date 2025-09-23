import os
import io
import json
import logging

import pytest
from httpx import AsyncClient, ASGITransport

from app.core.logging import get_logger, JsonLogFormatter
from app.core.settings import get_settings
from app.api.main import create_app
from app.model import runtime_manager
from app.model.runtime import FakeRuntime


@pytest.mark.asyncio
async def test_access_log_includes_required_fields_and_redacts_admin_key(monkeypatch):
    # Clear cached settings so get_settings reads environment again
    get_settings.cache_clear()
    # Ensure the settings pick up the secret before the app/settings are cached
    monkeypatch.setenv("ADMIN_API_KEY", "supersecret")

    # Configure in-memory logger BEFORE creating the app so middleware uses same logger instance
    logger = get_logger()
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())
    # Replace existing handlers to ensure we capture JSON lines reliably
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    # Ensure health endpoint sees a ready runtime
    monkeypatch.setattr(
        runtime_manager,
        "get_active_runtime",
        lambda: FakeRuntime(name="log-test", ready=True, model_id="log", backend="fake"),
    )

    # Create app (middleware will obtain the same logger instance)
    app = create_app()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/health")

    assert response.status_code == 200

    # Read captured logs; the access log should be the last emitted line
    raw = stream.getvalue().strip().splitlines()
    assert raw, "no logs captured"
    last_line = raw[-1]
    # Parse JSON line
    data = json.loads(last_line)

    # Required keys per spec
    required = ("time", "level", "msg", "request_id", "path", "method", "status", "latency_ms", "model_id", "backend")
    for key in required:
        assert key in data, f"missing key {key} in access log"

    # Secret must not appear in logs
    assert "supersecret" not in last_line
