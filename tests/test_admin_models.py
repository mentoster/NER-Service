import json
import os
from io import BytesIO
from datetime import datetime, timezone
import zipfile
import pytest

from httpx import AsyncClient, ASGITransport
from app.api.main import create_app
from app.core.settings import Settings
from app.model import runtime_manager
from app.model.runtime import FakeRuntime
from app.model.types import Label


def _make_settings(tmp_path, max_upload_mb=5):
    s = Settings()
    s.MODEL_STORAGE_PATH = str(tmp_path)
    s.MAX_UPLOAD_MB = max_upload_mb
    s.PREDICT_TIMEOUT_MS = 1000
    s.ADMIN_API_KEY = "adminkey"
    s.SECRET_KEY = "test-secret-key-not-for-production"
    return s


def _zip_bytes(files: dict) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            if isinstance(data, str):
                data = data.encode("utf-8")
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_list_models_empty_and_after_upload(tmp_path):
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        # initially empty
        r = await client.get("/api/admin/models", headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r.status_code == 200
        assert r.json() == []

        # build minimal valid zip
        labels = [label.value for label in Label if label is not Label.O]
        manifest = {"model_id": "m1", "backend": "onnx", "entry": {"onnx": "onnx/model.onnx"}}
        files = {
            "manifest.json": json.dumps(manifest),
            "labels.json": json.dumps(labels),
            "config.json": json.dumps({}),
            "onnx/model.onnx": "dummy",
        }
        data = _zip_bytes(files)

        files_payload = {"file": ("m1.zip", data, "application/zip")}
        r2 = await client.post("/api/admin/models/upload", files=files_payload, headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r2.status_code == 200
        body = r2.json()
        assert "model_id" in body and "checksum" in body and "validated" in body

        r3 = await client.get("/api/admin/models", headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r3.status_code == 200
        arr = r3.json()
        assert isinstance(arr, list)
        assert any(item["id"] == "m1" for item in arr)


@pytest.mark.asyncio
async def test_upload_rejects_large_or_wrong_mime(tmp_path):
    settings = _make_settings(tmp_path, max_upload_mb=1)
    app = create_app(settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        # wrong mime/extension
        files_payload = {"file": ("bad.txt", b"notazip", "text/plain")}
        r = await client.post("/api/admin/models/upload", files=files_payload, headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r.status_code == 415

        # oversized zip
        big = b"a" * (2 * 1024 * 1024)
        files_payload2 = {"file": ("big.zip", big, "application/zip")}
        r2 = await client.post("/api/admin/models/upload", files=files_payload2, headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r2.status_code == 413


@pytest.mark.asyncio
async def test_activate_returns_accepted_and_state_warming(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    # prepare a version on disk
    labels = [label.value for label in Label if label is not Label.O]
    manifest = {"model_id": "m2", "backend": "onnx", "entry": {"onnx": "onnx/model.onnx"}}
    files = {
        "manifest.json": json.dumps(manifest),
        "labels.json": json.dumps(labels),
        "config.json": json.dumps({}),
        "onnx/model.onnx": "dummy",
    }
    data = _zip_bytes(files)
    # store via route
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        r = await client.post("/api/admin/models/upload", files={"file": ("m2.zip", data, "application/zip")}, headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r.status_code == 200
        model_id = r.json()["model_id"]

        # monkeypatch activate_model to immediate accepted
        monkeypatch.setattr(
            runtime_manager,
            "activate_model",
            lambda *args, **kwargs: {"accepted": True, "state": "warming"},
        )
        # ensure get_model_status returns warming first then ready on subsequent calls
        monkeypatch.setattr(
            runtime_manager,
            "get_model_status",
            lambda mid: {"state": "warming", "errors": [], "activated_at": None}
            if mid == model_id
            else {"state": "idle", "errors": [], "activated_at": None},
        )

        r2 = await client.post("/api/admin/models/activate", json={"model_id": model_id}, headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r2.status_code == 200
        assert r2.json() == {"accepted": True, "state": "warming"}

        # simulate activation completed by changing get_model_status
        monkeypatch.setattr(
            runtime_manager,
            "get_model_status",
            lambda mid: {"state": "ready", "errors": [], "activated_at": datetime.now(timezone.utc).isoformat()}
            if mid == model_id
            else {"state": "idle", "errors": [], "activated_at": None},
        )
        r3 = await client.get(f"/api/admin/models/{model_id}/status", headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r3.status_code == 200
        st = r3.json()
        assert st["state"] == "ready"


@pytest.mark.asyncio
async def test_delete_inactive_succeeds_and_delete_active_returns_409(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    labels = [label.value for label in Label if label is not Label.O]
    manifest = {"model_id": "m3", "backend": "onnx", "entry": {"onnx": "onnx/model.onnx"}}
    files = {
        "manifest.json": json.dumps(manifest),
        "labels.json": json.dumps(labels),
        "config.json": json.dumps({}),
        "onnx/model.onnx": "dummy",
    }
    data = _zip_bytes(files)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        r = await client.post("/api/admin/models/upload", files={"file": ("m3.zip", data, "application/zip")}, headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r.status_code == 200
        model_id = r.json()["model_id"]

        # Ensure inactive delete succeeds
        monkeypatch.setattr(runtime_manager, "get_model_status", lambda _: {"state": "idle", "errors": [], "activated_at": None})
        monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: None)
        r2 = await client.delete(f"/api/admin/models/{model_id}", headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r2.status_code == 200
        assert r2.json().get("ok") is True

        # Re-upload to have a version to attempt delete while active
        r3 = await client.post("/api/admin/models/upload", files={"file": ("m3.zip", data, "application/zip")}, headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r3.status_code == 200
        model_id2 = r3.json()["model_id"]

        # Simulate active runtime
        fake = FakeRuntime(name="fake-active", ready=True, model_id=model_id2, backend="onnx")
        monkeypatch.setattr(
            runtime_manager,
            "get_model_status",
            lambda mid: {"state": "ready", "errors": [], "activated_at": datetime.now(timezone.utc).isoformat()}
            if mid == model_id2
            else {"state": "idle", "errors": [], "activated_at": None},
        )
        monkeypatch.setattr(runtime_manager, "get_active_runtime", lambda: fake)
        r4 = await client.delete(f"/api/admin/models/{model_id2}", headers={"x-api-key": settings.ADMIN_API_KEY})
        assert r4.status_code == 409
