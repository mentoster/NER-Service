import gzip
import json
import os
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.core.settings import Settings


def _make_settings(tmp_path: str) -> Settings:
    # Construct Settings overriding LOG_DIR and ADMIN_API_KEY for tests
    s = Settings(LOG_DIR=str(tmp_path), ADMIN_API_KEY="testkey")
    return s


def _write_lines(path: str, lines):
    with open(path, "w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(line.rstrip("\n") + "\n")


def _write_gz(path: str, lines):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for line in lines:
            fh.write(line.rstrip("\n") + "\n")


def test_logs_endpoint_requires_auth(tmp_path):
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    client = TestClient(app)

    r = client.get("/api/admin/logs")
    assert r.status_code in (401, 403)


def test_logs_endpoint_returns_tail_and_level_filter(tmp_path):
    settings = _make_settings(tmp_path)
    # create two files: rotated older and current newer
    log_old = tmp_path / "app.log.1"
    log_new = tmp_path / "app.log"
    lines_old = [
        json.dumps({"time": "2025-01-01T00:00:00", "level": "INFO", "msg": "old info"}),
        json.dumps({"time": "2025-01-01T00:00:01", "level": "ERROR", "msg": "old error"}),
    ]
    lines_new = [
        json.dumps({"time": "2025-01-01T00:00:02", "level": "INFO", "msg": "new info"}),
        json.dumps({"time": "2025-01-01T00:00:03", "level": "ERROR", "msg": "new error"}),
    ]
    _write_lines(str(log_old), lines_old)
    _write_lines(str(log_new), lines_new)

    app = create_app(settings)
    client = TestClient(app)
    headers = {"x-api-key": settings.ADMIN_API_KEY}
    # request only ERROR level
    r = client.get("/api/admin/logs?level=error&limit=10", headers=headers)
    assert r.status_code == 200
    data = r.json()
    # Expect newest-first order and only error entries
    assert isinstance(data, list)
    assert len(data) == 2
    assert data[0]["msg"] == "new error"
    assert data[1]["msg"] == "old error"


def test_log_reader_handles_rotation_and_partial_lines(tmp_path):
    settings = _make_settings(tmp_path)
    # Create a gzip rotated file and a current file with partial trailing line
    gz_path = tmp_path / "app.log.2.gz"
    cur_path = tmp_path / "app.log"
    gz_lines = [
        json.dumps({"time": "2025-01-01T00:00:00", "level": "INFO", "msg": "gz one"}),
        json.dumps({"time": "2025-01-01T00:00:01", "level": "INFO", "msg": "gz two"}),
    ]
    cur_lines = [
        json.dumps({"time": "2025-01-01T00:00:02", "level": "INFO", "msg": "cur one"}),
        json.dumps({"time": "2025-01-01T00:00:03", "level": "INFO", "msg": "cur two"})[:-5],  # partial line
    ]
    _write_gz(str(gz_path), gz_lines)
    # write current with one complete and one partial line (no trailing newline on partial)
    with open(str(cur_path), "w", encoding="utf-8") as fh:
        fh.write(cur_lines[0] + "\n")
        fh.write(cur_lines[1])

    from app.core.log_reader import tail_json_logs

    res = tail_json_logs(str(tmp_path), "app.log", limit=10, level=None)
    # should include cur two (if parseable) and cur one and gz entries
    assert isinstance(res, list)
    # cur two is partial and should be skipped; expect 3 entries
    assert len(res) == 3
    assert res[0]["msg"] == "cur one"


def test_log_reader_redacts_secrets_and_skips_malformed(tmp_path):
    settings = _make_settings(tmp_path)
    path = tmp_path / "app.log"
    lines = [
        json.dumps({"time": "2025-01-01T00:00:00", "level": "INFO", "msg": "ok", "secret_token": "abc123"}),
        "not json line",
        json.dumps({"time": "2025-01-01T00:00:02", "level": "INFO", "msg": "ok2", "password": "p"}),
    ]
    _write_lines(str(path), lines)

    from app.core.log_reader import tail_json_logs

    res = tail_json_logs(str(tmp_path), "app.log", limit=10, level=None)
    assert len(res) == 2
    # ensure redactions are present in any returned entry
    keys_secret = [e.get("secret_token") for e in res]
    keys_password = [e.get("password") for e in res]
    assert "[REDACTED]" in keys_secret
    assert "[REDACTED]" in keys_password
