import json
import os
from io import BytesIO
from pathlib import Path
import zipfile

import pytest

from app.core.settings import Settings
import app.core.settings as settings_mod
from app.model.runtime import FakeRuntime, InferenceError
from app.model.types import Label
from app.model.loader import (
    store_zip,
    extract,
    validate,
    UploadError,
    BundleValidationError,
)


def _make_settings(tmp_path: Path, max_upload_mb: int = 5) -> Settings:
    s = Settings()
    s.MODEL_STORAGE_PATH = str(tmp_path)
    s.MAX_UPLOAD_MB = max_upload_mb
    s.PREDICT_TIMEOUT_MS = 1000
    return s


def _zip_bytes(files: dict) -> bytes:
    """Helper to build an in-memory zip archive from a dict of name->bytes/str."""
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            if isinstance(data, str):
                data = data.encode("utf-8")
            zf.writestr(name, data)
    return buf.getvalue()


def test_store_zip_rejects_large_or_non_zip(tmp_path, monkeypatch):
    # small MAX_UPLOAD_MB to make tests fast
    monkeypatch.setattr(settings_mod, "get_settings", lambda: _make_settings(tmp_path, max_upload_mb=1))

    # Oversized payload (>1 MB)
    big = BytesIO(b"a" * (2 * 1024 * 1024))
    with pytest.raises(UploadError):
        store_zip(big, "big.zip")

    # Non-zip payload
    bad = BytesIO(b"notazip")
    with pytest.raises(UploadError):
        store_zip(bad, "notzip.zip")


def test_extract_prevents_path_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "get_settings", lambda: _make_settings(tmp_path))

    # Create zip with a traversal entry and a normal file
    files = {
        "../evil.txt": "malicious",
        "good.txt": "hello",
    }
    data = _zip_bytes(files)
    zip_path = tmp_path / "safe-abcdef.zip"
    zip_path.write_bytes(data)

    # extract should skip traversal and not write evil.txt outside version dir
    version_dir = extract(str(zip_path))
    version_dir_p = Path(version_dir)
    assert (version_dir_p / "good.txt").exists()
    # Ensure evil.txt not created at tmp_path.parent or tmp_path
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path.parent / "evil.txt").exists()


def test_validate_missing_files_and_label_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "get_settings", lambda: _make_settings(tmp_path))

    # Create version dir with missing labels.json and manifest
    version_dir = tmp_path / "missing" / "sha1"
    version_dir.mkdir(parents=True)
    # only put config.json
    (version_dir / "config.json").write_text(json.dumps({"k": "v"}), encoding="utf-8")

    # runtime factory shouldn't be called, but provide a dummy
    def rf(_vd, _labels):  # Parameters required by interface but unused in test
        return FakeRuntime()

    res = validate(str(version_dir), runtime_factory=rf)
    assert res.validated is False
    assert any("labels.json" in e or "manifest.json" in e for e in res.errors)
    # validation.json persisted
    vfile = version_dir / "validation.json"
    assert vfile.exists()
    body = json.loads(vfile.read_text(encoding="utf-8"))
    assert body["validated"] is False


def test_validate_smoke_inference_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "get_settings", lambda: _make_settings(tmp_path))

    # Create minimal structure for hf backend
    version_dir = tmp_path / "m" / "s"
    (version_dir / "hf").mkdir(parents=True)
    (version_dir / "tokenizer").mkdir(parents=True)
    # correct labels but we'll force runtime to fail
    labels = [label.value for label in Label if label is not Label.O]
    (version_dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (version_dir / "manifest.json").write_text(json.dumps({"model_id": "m", "backend": "hf"}), encoding="utf-8")
    (version_dir / "config.json").write_text(json.dumps({}), encoding="utf-8")

    def rf(_vd, _lbls):  # Parameters required by interface but unused in test
        # runtime.predict will raise InferenceError via raise_on_predict
        return FakeRuntime(raise_on_predict=Exception("boom"))

    res = validate(str(version_dir), runtime_factory=rf)
    assert res.validated is False
    assert any("smoke inference" in e or "runtime" in e or "failed to initialize" in e for e in res.errors)
    body = json.loads((version_dir / "validation.json").read_text(encoding="utf-8"))
    assert body["validated"] is False


def test_full_happy_path(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "get_settings", lambda: _make_settings(tmp_path))

    # Build a minimal valid zip for onnx backend
    labels = [label.value for label in Label if label is not Label.O]
    manifest = {"model_id": "best", "backend": "onnx", "entry": {"onnx": "onnx/model.onnx"}}
    files = {
        "manifest.json": json.dumps(manifest),
        "labels.json": json.dumps(labels),
        "config.json": json.dumps({}),
        "onnx/model.onnx": "dummy",
    }
    data = _zip_bytes(files)

    # store zip
    meta = store_zip(BytesIO(data), "best-abcdef.zip")
    assert "checksum" in meta and "model_id" in meta and "zip_path" in meta

    # extract
    version_dir = extract(meta["zip_path"])
    # validate with FakeRuntime that returns tokens (default behavior)
    def rf(_vd, lbls):  # vd unused, lbls passed to FakeRuntime
        return FakeRuntime(labels=lbls)

    res = validate(version_dir, runtime_factory=rf)
    assert res.validated is True
    vfile = Path(version_dir) / "validation.json"
    assert vfile.exists()
    body = json.loads(vfile.read_text(encoding="utf-8"))
    assert body["validated"] is True
    # checksum persisted should match stored checksum
    assert body["checksum"] == res.checksum
