import json
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.core.settings import Settings


def _make_settings(tmp_path) -> Settings:
    settings = Settings(
        ADMIN_API_KEY="test-admin",
        PREDICT_LOGGING_ENABLED=True,
        PREDICT_LOG_DIR=str(tmp_path),
    )
    settings.validate_runtime()
    return settings


def _write_predict_logs(dir_path, entries):
    with open(dir_path / "predict-log-20250101.jsonl", "w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry) + "\n")


def test_predict_logs_requires_auth(tmp_path):
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    client = TestClient(app)

    r = client.get("/api/admin/predict-logs")
    assert r.status_code in (401, 403)


def test_predict_logs_returns_entries_and_cursor(tmp_path):
    settings = _make_settings(tmp_path)
    now = datetime(2025, 1, 1, 10, 0, 0)
    entries = [
        {
            "timestamp": (now - timedelta(minutes=idx)).isoformat(timespec="milliseconds"),
            "request_id": f"req-{idx}",
            "client_ip": "203.0.113.1",
            "forwarded_for": None,
            "model_id": "model-a",
            "backend": "onnx",
            "status_code": 200,
            "latency_ms": 12.5 + idx,
            "input_sha256": f"hash-{idx}",
            "input_preview": None,
            "error_code": None,
            "response_size": 512,
        }
        for idx in range(3)
    ]
    _write_predict_logs(tmp_path, entries)

    app = create_app(settings)
    client = TestClient(app)
    headers = {"x-api-key": settings.ADMIN_API_KEY}

    r = client.get("/api/admin/predict-logs?limit=1", headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert body["has_more"] is True
    assert len(body["entries"]) == 1
    cursor = body["next_cursor"]
    assert cursor

    r2 = client.get(f"/api/admin/predict-logs?limit=5&cursor={cursor}", headers=headers)
    assert r2.status_code == 200
    body2 = r2.json()
    assert len(body2["entries"]) >= 1


def test_predict_logs_export_filters_range(tmp_path):
    settings = _make_settings(tmp_path)
    now = datetime(2025, 1, 1, 12, 0, 0)
    entries = [
        {
            "timestamp": (now + timedelta(minutes=idx)).isoformat(timespec="milliseconds"),
            "request_id": f"exp-{idx}",
            "client_ip": "198.51.100.2",
            "forwarded_for": None,
            "model_id": "model-b",
            "backend": "onnx",
            "status_code": 200,
            "latency_ms": 4.2,
            "input_sha256": f"exp-hash-{idx}",
            "input_preview": None,
            "error_code": None,
            "response_size": 128,
        }
        for idx in range(3)
    ]
    _write_predict_logs(tmp_path, entries)

    app = create_app(settings)
    client = TestClient(app)
    headers = {"x-api-key": settings.ADMIN_API_KEY}

    start = entries[0]["timestamp"]
    end = entries[1]["timestamp"]
    r = client.get(
        f"/api/admin/predict-logs/export?start={start}&end={end}",
        headers=headers,
    )
    assert r.status_code == 200
    lines = [line for line in r.text.strip().splitlines() if line]
    assert len(lines) == 2
    payloads = [json.loads(line) for line in lines]
    assert payloads[0]["request_id"].startswith("exp-0")


def test_predict_logs_disabled_returns_404(tmp_path):
    settings = Settings(
        ADMIN_API_KEY="key",
        PREDICT_LOGGING_ENABLED=False,
        PREDICT_LOG_DIR=str(tmp_path),
    )
    settings.validate_runtime()
    app = create_app(settings)
    client = TestClient(app)
    headers = {"x-api-key": settings.ADMIN_API_KEY}

    r = client.get("/api/admin/predict-logs", headers=headers)
    assert r.status_code == 404
