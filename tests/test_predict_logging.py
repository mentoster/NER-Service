import asyncio
import json
import re
from datetime import datetime
from pathlib import Path

import pytest
from httpx import AsyncClient, ASGITransport

from app.api.main import create_app
from app.core import metrics as metrics_core
from app.core.settings import Settings
from app.model.runtime import FakeRuntime
from app.model.types import Label, TokenLabel
import app.model.runtime_manager as runtime_manager
from app.services.predict_logging import PredictLogRecord, PredictLogService


def _metric_value(metric_name: str) -> float:
    content = metrics_core.generate_latest_metrics().decode("utf-8")
    pattern = rf"{re.escape(metric_name)}\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
    match = re.search(pattern, content)
    return float(match.group(1)) if match else 0.0


def test_settings_predict_logging_creates_directory(tmp_path):
    log_dir = tmp_path / "predict"
    settings = Settings(PREDICT_LOGGING_ENABLED=True, PREDICT_LOG_DIR=str(log_dir))
    settings.validate_runtime()
    resolved = Path(settings.PREDICT_LOG_DIR)
    assert resolved.exists() and resolved.is_dir()
    assert settings.PREDICT_LOGGING_ENABLED is True


def test_settings_predict_logging_invalid_path_disables(tmp_path):
    file_path = tmp_path / "file.txt"
    file_path.write_text("noop", encoding="utf-8")
    settings = Settings(PREDICT_LOGGING_ENABLED=True, PREDICT_LOG_DIR=str(file_path))
    settings.validate_runtime()
    assert settings.PREDICT_LOGGING_ENABLED is False


@pytest.mark.asyncio
async def test_predict_log_service_writes_records_and_metrics(tmp_path):
    service = PredictLogService(
        directory=tmp_path,
        queue_maxsize=4,
        max_file_mb=5,
        flush_interval_s=0.05,
        batch_size=1,
    )
    await service.start()
    record = PredictLogRecord(
        timestamp=datetime.utcnow(),
        request_id="req-1",
        client_ip="127.0.0.1",
        forwarded_for=None,
        input_sha256="abcd",
        input_preview=None,
        model_id="model-a",
        backend="onnx",
        latency_ms=12.34,
        status_code=200,
        error_code=None,
        response_size=256,
    )
    before_written = _metric_value("predict_logs_written_total")
    assert await service.enqueue(record) is True
    await asyncio.sleep(0.1)
    await service.shutdown()

    files = list(tmp_path.glob("predict-log-*.jsonl"))
    assert files, "predict log files not created"
    payloads = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines() if line]
    assert any(p.get("request_id") == "req-1" for p in payloads)

    after_written = _metric_value("predict_logs_written_total")
    assert after_written >= before_written + 1


@pytest.mark.asyncio
async def test_predict_log_service_queue_drop_updates_metrics(tmp_path):
    service = PredictLogService(directory=tmp_path, queue_maxsize=1, flush_interval_s=0.5, batch_size=10)
    service._queue = asyncio.Queue(maxsize=1)

    record = PredictLogRecord(
        timestamp=datetime.utcnow(),
        request_id="req-a",
        client_ip=None,
        forwarded_for=None,
        input_sha256="hash",
        input_preview=None,
        model_id=None,
        backend=None,
        latency_ms=1.0,
        status_code=200,
        error_code=None,
        response_size=42,
    )

    before_dropped = _metric_value("predict_logs_dropped_total")
    assert await service.enqueue(record) is True
    second = PredictLogRecord(
        timestamp=datetime.utcnow(),
        request_id="req-b",
        client_ip=None,
        forwarded_for=None,
        input_sha256="hash2",
        input_preview=None,
        model_id=None,
        backend=None,
        latency_ms=1.0,
        status_code=200,
        error_code=None,
        response_size=42,
    )
    assert await service.enqueue(second) is False
    after_dropped = _metric_value("predict_logs_dropped_total")
    assert after_dropped >= before_dropped + 1


@pytest.mark.asyncio
async def test_predict_route_persists_log_entry(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    settings = Settings(PREDICT_LOGGING_ENABLED=True, PREDICT_LOG_DIR=str(log_dir))
    settings.validate_runtime()
    fake_runtime = FakeRuntime(
        name="fake",
        tokens=[TokenLabel(text="milk", start=0, end=4, label=Label.B_TYPE)],
        ready=True,
        model_id="model-z",
        backend="onnx",
    )
    monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: fake_runtime)

    app = create_app(settings)
    assert getattr(app.state, "predict_logger", None) is not None
    app.state.predict_logger._flush_interval_s = 0.01
    app.state.predict_logger._batch_size = 1

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post("/api/predict", json={"input": "milk"})
        assert response.status_code == 200
        await asyncio.sleep(0.05)

    files = sorted(log_dir.glob("predict-log-*.jsonl"))
    assert files
    contents = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines() if line]
    assert any(entry.get("model_id") == "model-z" for entry in contents)
