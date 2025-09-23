from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Callable, List, Optional, Sequence

from app.core.logging import get_logger
from app.core.settings import Settings, get_settings
from app.model.runtime import BaseRuntime, InferenceError, InferenceTimeout, RuntimeNotReady
from app.model.types import Label
from app.model import runtime_manager

_logger = get_logger(__name__)


class UploadError(Exception):
    """Raised when upload validation/storage fails."""


class BundleValidationError(Exception):
    """Raised for validation failures (used internally)."""


@dataclass
class ValidationResult:
    model_id: str
    checksum: str
    validated: bool
    errors: List[str]


def _safe_filename(name: str) -> str:
    # Simple sanitizer: keep alnum, dash, underscore, dot
    return "".join(c for c in name if c.isalnum() or c in "-_.").strip("-_.")


def _compute_sha256_bytesstream(b: bytes) -> str:
    h = hashlib.sha256()
    h.update(b)
    return h.hexdigest()


def store_zip(fileobj: BinaryIO, filename: str, settings: Settings | None = None) -> dict:
    """
    Store uploaded zip file, perform basic validations and compute checksum.

    Returns metadata dict: {"model_id","checksum","zip_path"}
    Raises UploadError on validation failures.
    """
    if settings is None:
        settings = get_settings()
    max_bytes = int(settings.MAX_UPLOAD_MB) * 1024 * 1024

    # Read content into memory (tests use small zips). Use streaming read for safety when possible.
    try:
        buf = BytesIO()
        total = 0
        chunk_size = 64 * 1024
        while True:
            chunk = fileobj.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise UploadError(f"upload exceeds configured MAX_UPLOAD_MB ({settings.MAX_UPLOAD_MB} MB)")
            buf.write(chunk)
        data = buf.getvalue()
    except UploadError:
        raise
    except Exception as exc:
        _logger.error("failed to read upload file", extra={"msg": str(exc)})
        raise UploadError("failed to read uploaded file") from exc

    # Validate extension and zip magic
    if not filename.lower().endswith(".zip"):
        raise UploadError("unsupported file type: expected .zip")
    try:
        if not zipfile.is_zipfile(BytesIO(data)):
            raise UploadError("uploaded file is not a valid ZIP archive")
    except UploadError:
        raise
    except Exception as exc:
        _logger.error("zip inspection failed", extra={"msg": str(exc)})
        raise UploadError("failed to inspect zip file") from exc

    checksum = _compute_sha256_bytesstream(data)

    # Try to derive model_id from manifest inside zip
    model_id = None
    try:
        with zipfile.ZipFile(BytesIO(data)) as zf:
            if "manifest.json" in zf.namelist():
                try:
                    with zf.open("manifest.json") as fh:
                        m = json.load(fh)
                        if isinstance(m, dict) and "model_id" in m and isinstance(m["model_id"], str):
                            model_id = _safe_filename(m["model_id"])
                except Exception:
                    # ignore manifest parse errors; fallback to filename
                    model_id = None
    except Exception:
        # safe fallback
        model_id = None

    if not model_id:
        model_id = _safe_filename(Path(filename).stem or "model")

    # Save original zip under MODEL_STORAGE_PATH/archives/
    base = Path(settings.MODEL_STORAGE_PATH)
    archives = base / "archives"
    try:
        archives.mkdir(parents=True, exist_ok=True)
        target = archives / f"{model_id}-{checksum}.zip"
        # Write atomically
        tmp_target = archives / f".tmp-{checksum}.zip"
        with open(tmp_target, "wb") as fh:
            fh.write(data)
        os.replace(str(tmp_target), str(target))
    except Exception as exc:
        _logger.exception("failed to persist uploaded zip", extra={"model_id": model_id})
        raise UploadError("failed to persist uploaded file") from exc

    _logger.info("stored model archive", extra={"model_id": model_id, "checksum": checksum, "zip_path": str(target)})
    return {"model_id": model_id, "checksum": checksum, "zip_path": str(target)}


def _is_within_directory(directory: Path, target: Path) -> bool:
    try:
        directory = directory.resolve()
        target = target.resolve()
        return str(target).startswith(str(directory))
    except Exception:
        return False


def extract(zip_path: str, settings: Settings | None = None) -> str:
    """
    Safely extract zip archive at zip_path into MODEL_STORAGE_PATH/<model_id>/<sha>/ and return version_dir.
    Prevents path traversal and uses atomic move.
    """
    if settings is None:
        settings = get_settings()
    base = Path(settings.MODEL_STORAGE_PATH)

    zip_path_p = Path(zip_path)
    if not zip_path_p.exists():
        raise FileNotFoundError(f"zip archive not found: {zip_path}")

    # Derive model_id and sha from filename if possible
    name = zip_path_p.name
    sha = None
    model_id = None
    if "-" in name and name.lower().endswith(".zip"):
        # Expect format <model_id>-<sha>.zip
        try:
            stem = name[:-4]
            model_id_part, sha_part = stem.rsplit("-", 1)
            if all(c in "0123456789abcdef" for c in sha_part.lower()):
                model_id = _safe_filename(model_id_part)
                sha = sha_part
        except Exception:
            model_id = None

    # If not derived, compute checksum of file to use as sha and filename stem for id
    if not sha or not model_id:
        # compute sha
        h = hashlib.sha256()
        with open(zip_path_p, "rb") as fh:
            for chunk in iter(lambda: fh.read(64 * 1024), b""):
                h.update(chunk)
        sha = h.hexdigest()
        model_id = _safe_filename(zip_path_p.stem or "model")

    version_dir = base / model_id / sha
    if version_dir.exists():
        _logger.info("version dir already exists, returning existing", extra={"version_dir": str(version_dir)})
        return str(version_dir)

    # Extract safely to temp dir
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        try:
            with zipfile.ZipFile(zip_path_p, "r") as zf:
                for member in zf.infolist():
                    member_name = member.filename
                    # refuse absolute paths
                    if os.path.isabs(member_name):
                        _logger.warning("skipping absolute path in zip", extra={"member": member_name})
                        continue
                    # refuse traversal
                    if ".." in Path(member_name).parts:
                        _logger.warning("skipping path traversal entry in zip", extra={"member": member_name})
                        continue
                    # Build target path and ensure within temp dir
                    target_path = td_path / member_name
                    target_dir = target_path.parent
                    target_dir.mkdir(parents=True, exist_ok=True)
                    if member.is_dir():
                        # ensure directory
                        target_path.mkdir(parents=True, exist_ok=True)
                        continue
                    # For files, extract content safely
                    with zf.open(member) as rf, open(target_path, "wb") as wf:
                        shutil.copyfileobj(rf, wf)
        except zipfile.BadZipFile as exc:
            _logger.error("bad zip file during extraction", extra={"msg": str(exc)})
            raise BundleValidationError("bad zip file") from exc
        except Exception as exc:
            _logger.exception("failed during zip extraction", extra={"msg": str(exc)})
            raise BundleValidationError("failed during extraction") from exc

        # Move temp dir to final location atomically
        try:
            # Ensure parent exists
            version_dir_parent = version_dir.parent
            version_dir_parent.mkdir(parents=True, exist_ok=True)
            # Use replace/move
            # shutil.move will work across filesystems; prefer os.replace when dest doesn't exist
            if version_dir.exists():
                # race: already created
                shutil.rmtree(td_path)
                return str(version_dir)
            # Attempt atomic replace by moving tempdir to version_dir (same filesystem ideally)
            try:
                os.replace(str(td_path), str(version_dir))
            except Exception:
                # fallback to shutil.move
                shutil.move(str(td_path), str(version_dir))
        except Exception as exc:
            _logger.exception("failed to move extracted content to final location", extra={"msg": str(exc)})
            raise BundleValidationError("failed to move extracted content") from exc

    _logger.info("extracted archive", extra={"model_id": model_id, "sha": sha, "version_dir": str(version_dir)})
    return str(version_dir)


def _read_json_file(path: Path) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def validate(
    version_dir: str,
    runtime_factory: Callable[[str, Sequence[str]], BaseRuntime],
    settings: Settings | None = None,
) -> ValidationResult:
    """
    Validate extracted version directory and persist validation.json.

    Returns ValidationResult dataclass.
    """
    if settings is None:
        settings = get_settings()
    vd = Path(version_dir)
    errors: List[str] = []
    validated = False
    model_id = vd.parent.name if vd.parent.name else "unknown"
    checksum = vd.name if vd.name else ""

    # Basic required files
    manifest = _read_json_file(vd / "manifest.json")
    labels = _read_json_file(vd / "labels.json")
    config = _read_json_file(vd / "config.json")

    if manifest is None:
        errors.append("manifest.json missing or unreadable")
    else:
        # if manifest contains model_id/backend, prefer those
        try:
            mid = manifest.get("model_id")
            if isinstance(mid, str) and mid:
                model_id = _safe_filename(mid)
            # prefer checksum from manifest if present (optional)
            mck = manifest.get("checksum")
            if isinstance(mck, str) and mck:
                checksum = mck
        except Exception:
            pass

    if labels is None:
        errors.append("labels.json missing or unreadable")
    else:
        if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
            errors.append("labels.json must be a JSON array of strings")
        else:
            # enforce exact set
            expected = {label.value for label in Label if label != Label.O}
            provided = set(labels)
            if provided != expected:
                errors.append(f"labels.json mismatch: expected {sorted(expected)}, got {sorted(provided)}")

    if config is None:
        errors.append("config.json missing or unreadable")

    # Determine backend and check presence of corresponding directories/files
    backend = None
    try:
        if manifest and isinstance(manifest, dict):
            entry = manifest.get("entry", {})
            # prefer entry.backend or manifest.backend
            backend = manifest.get("backend") or (entry.get("backend") if isinstance(entry, dict) else None)
            # if entry contains explicit paths, check them
            if isinstance(entry, dict):
                for k, v in entry.items():
                    if k == "backend":
                        continue
                    if isinstance(v, str):
                        pathp = vd / v
                        if not pathp.exists():
                            errors.append(f"manifest entry path not found: {v}")
    except Exception:
        pass

    # If backend not declared, infer by directories
    if not backend:
        if (vd / "onnx").exists():
            backend = "onnx"
        elif (vd / "hf").exists():
            backend = "hf"

    if backend not in {"onnx", "hf"}:
        errors.append("backend not specified in manifest and not inferable (onnx/ or hf/ missing)")

    # Verify required dirs for backend
    if backend == "onnx":
        if not (vd / "onnx").exists():
            errors.append("onnx/ directory missing for onnx backend")
    if backend == "hf":
        if not (vd / "hf").exists():
            errors.append("hf/ directory missing for hf backend")
        if not (vd / "tokenizer").exists():
            errors.append("tokenizer/ directory missing for hf backend")

    # Compute checksum: try to find archive in storage archives
    try:
        archives = Path(settings.MODEL_STORAGE_PATH) / "archives"
        candidate = None
        if archives.exists():
            for p in archives.glob(f"{model_id}-*.zip"):
                # parse sha
                name = p.name
                try:
                    _, sh = name.rsplit("-", 1)
                    sh = sh[:-4] if sh.endswith(".zip") else sh
                    # if folder sha matches, adopt; else prefer manifest checksum if present
                    if sh == checksum or checksum == "":
                        checksum = sh
                        candidate = p
                        break
                except Exception:
                    continue
        # if a candidate archive found, compute its sha and compare
        if candidate and candidate.exists():
            h = hashlib.sha256()
            with open(candidate, "rb") as fh:
                for chunk in iter(lambda: fh.read(64 * 1024), b""):
                    h.update(chunk)
            actual = h.hexdigest()
            if checksum and actual != checksum:
                errors.append("archive checksum mismatch")
            checksum = actual
    except Exception:
        # non-fatal
        pass

    # Smoke inference: only attempt when prior file checks passed enough to create runtime
    if not errors:
        # prepare labels list
        labels_list = labels if isinstance(labels, list) else []
        try:
            runtime = runtime_factory(version_dir, labels_list)
            # runtime.predict is async; enforce timeout
            timeout_ms = int(getattr(settings, "PREDICT_TIMEOUT_MS", 5000))
            # Attempt predictable short inference; pick canonical string
            canonical = "1 л"
            try:
                result = runtime.predict(canonical, timeout_ms)
                if asyncio.iscoroutine(result):
                    timeout_s = timeout_ms / 1000.0
                    try:
                        # If we're already in an event loop, run in a separate thread with its own loop.
                        asyncio.get_running_loop()
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                            tokens = pool.submit(
                                lambda: asyncio.run(asyncio.wait_for(result, timeout=timeout_s))
                            ).result()
                    except RuntimeError:
                        # No running loop in this thread; safe to run directly.
                        tokens = asyncio.run(asyncio.wait_for(result, timeout=timeout_s))
                else:
                    _logger.warning(
                        "runtime predict returned non-coroutine",
                        extra={"runtime": getattr(runtime, "name", type(runtime).__name__)},
                    )
                    tokens = result
                if not tokens:
                    errors.append("smoke inference returned no tokens")
                else:
                    validated = True
            except InferenceTimeout:
                errors.append("smoke inference timeout")
            except RuntimeNotReady:
                errors.append("runtime not ready during smoke inference")
            except InferenceError:
                errors.append("runtime error during smoke inference")
            except Exception:
                errors.append("unexpected error during smoke inference")
        except Exception as exc:
            errors.append(f"failed to initialize runtime: {exc}")

    # Persist validation.json atomically
    checked_at = datetime.now(timezone.utc).isoformat()
    payload = {"model_id": model_id, "checksum": checksum, "validated": validated, "errors": errors, "checked_at": checked_at}
    try:
        vd_path = Path(version_dir)
        vd_path.mkdir(parents=True, exist_ok=True)
        tmp = vd_path / ".validation.json.tmp"
        final = vd_path / "validation.json"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(str(tmp), str(final))
    except Exception:
        _logger.exception("failed to write validation.json", extra={"version_dir": version_dir})

    result = ValidationResult(model_id=model_id, checksum=checksum, validated=validated, errors=errors)

    return result


# Convenience helper: enqueue activation of a model version using the RuntimeManager.
def enqueue_activation(model_id: str, version_dir: str, backend: str, labels: Sequence[str]) -> dict:
    """
    Convenience wrapper used by admin endpoints/loaders to request activation.
    Returns runtime_manager.activate_model(...) result which is immediate accepted response.
    """
    try:
        return runtime_manager.activate_model(model_id, version_dir, backend, labels)
    except Exception as exc:
        _logger.exception("failed to enqueue activation", extra={"model_id": model_id, "version_dir": version_dir})
        return {"accepted": False, "state": "failed", "errors": [str(exc)]}
