from __future__ import annotations

import asyncio
import inspect
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

from fastapi import APIRouter, Response, Depends, Body, Request, UploadFile, File, status
from fastapi.responses import StreamingResponse

# Import Prometheus helpers from core.metrics (best-effort)
try:
    from app.core.metrics import generate_latest_metrics, CONTENT_TYPE_LATEST, inc_error  # type: ignore
except Exception:
    # graceful fallback when metrics subsystem not available
    def generate_latest_metrics() -> bytes:  # type: ignore
        return b""
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"  # type: ignore

from app.api import schemas
from app.api.errors import raise_http_error
from app.core.settings import Settings, get_settings
from app.model import runtime_manager
from app.core.log_reader import tail_json_logs
from app.model import loader as model_loader

# Reuse auth implementation in app.api.auth
from app.api import auth as auth_mod

admin_router = APIRouter(prefix="/api/admin", tags=["Admin"])


def _resolve_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def _ensure_predict_logging_enabled(request: Request) -> tuple[Settings, Path]:
    settings = _resolve_settings(request)
    if not getattr(settings, "PREDICT_LOGGING_ENABLED", False):
        raise_http_error(404, "predict_logging_disabled", "predict logging is not enabled")
    log_dir_str = getattr(settings, "PREDICT_LOG_DIR", None)
    if not log_dir_str:
        raise_http_error(404, "predict_logging_unavailable", "predict log directory not configured")
    log_dir = Path(log_dir_str).expanduser()
    if not log_dir.exists() or not log_dir.is_dir():
        raise_http_error(404, "predict_logging_unavailable", "predict log directory not found")
    return settings, log_dir


def _iter_predict_log_files(log_dir: Path, reverse: bool = True) -> List[Path]:
    files: List[tuple[int, int, Path]] = []
    for path in log_dir.glob("predict-log-*.jsonl"):
        name = path.name
        if not name.startswith("predict-log-") or not name.endswith(".jsonl"):
            continue
        body = name[len("predict-log-") : -len(".jsonl")]
        index = 0
        if "-" in body:
            date_part, idx_part = body.split("-", 1)
        else:
            date_part, idx_part = body, "0"
        try:
            date_key = int(date_part)
        except ValueError:
            continue
        try:
            index = int(idx_part)
        except ValueError:
            index = 0
        files.append((date_key, index, path))
    files.sort(key=lambda item: (item[0], item[1]), reverse=reverse)
    return [path for _, _, path in files]


def _iter_jsonl_reverse(path: Path, chunk_size: int = 8192):
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        file_size = fh.tell()
        if file_size == 0:
            return
        buffer = b""
        pos = file_size
        while pos > 0:
            read_size = chunk_size if pos >= chunk_size else pos
            pos -= read_size
            fh.seek(pos)
            chunk = fh.read(read_size)
            buffer = chunk + buffer
            lines = buffer.split(b"\n")
            buffer = lines[0]
            for part in reversed(lines[1:]):
                text = part.decode("utf-8", errors="replace").strip()
                if text:
                    yield text
        if buffer:
            text = buffer.decode("utf-8", errors="replace").strip()
            if text:
                yield text


@admin_router.post("/login", operation_id="admin_login", tags=["admin"])
def login(payload: schemas.AdminLoginRequest, request: Request, response: Response):
    """
    Admin login: rate-limited by client IP. Accepts JSON body: { "api_key": "..." }.
    On success, issues an HttpOnly signed session cookie.
    """
    # Prefer Settings instance attached to the app by create_app; fallback to global get_settings()
    settings = getattr(request.app.state, "settings", None) or get_settings()

    # Determine client IP (best-effort)
    ip = "unknown"
    try:
        ip = request.client.host or "unknown"
    except Exception:
        pass

    # Ensure limiter is present and configured to settings
    limiter = getattr(auth_mod, "_limiter", None)
    if limiter is None:
        limiter = auth_mod.LoginRateLimiter(limit_per_min=settings.RATE_LIMIT_LOGIN_PER_MIN)
        auth_mod._limiter = limiter  # type: ignore[attr-defined]

    if not limiter.allow(ip):
        try:
            inc_error("auth_rate_limited")
        except Exception:
            pass
        # Rate limited
        raise_http_error(429, "rate_limited", "too many login attempts")

    # Validate API key
    if not settings.ADMIN_API_KEY or payload.api_key != settings.ADMIN_API_KEY:
        try:
            inc_error("auth")
        except Exception:
            pass
        raise_http_error(401, "unauthenticated", "invalid credentials")

    # Success: issue session cookie (pass resolved settings so TTL/secret are consistent)
    auth_mod.create_session_cookie(response, auth_mod.AdminPrincipal(), settings=settings)
    return {"ok": True}


@admin_router.post("/logout", operation_id="admin_logout", tags=["admin"])
def logout(response: Response):
    """
    Clear admin session cookie (no-op if absent).
    """
    auth_mod.clear_session_cookie(response)
    return {"ok": True}


@admin_router.get("/metrics", operation_id="admin_metrics", tags=["admin"])
def metrics(dep: None = Depends(auth_mod.require_admin)):
    """
    Prometheus metrics exposition endpoint.
    Protected by admin dependency.
    """
    content = generate_latest_metrics()
    return Response(content=content, media_type=CONTENT_TYPE_LATEST)
@admin_router.get("/logs", operation_id="admin_logs", tags=["admin"])
def admin_logs(request: Request, level: Optional[str] = None, limit: int = 100, dep: None = Depends(auth_mod.require_admin)):
    """
    Retrieve recent JSON log entries (most recent first).

    Query parameters:
      - level: optional, case-insensitive (e.g., "error", "warn", "info")
      - limit: optional, default 100, maximum 1000

    Returns a JSON array of log objects (newest first). Sensitive fields (secret*, token, password)
    and exception stacks ("exc") are redacted.

    Examples:
      GET /api/admin/logs?level=error&limit=50
      Response: [{ "time": "2025-01-01T00:00:00", "level": "ERROR", "msg": "..." }, ...]
    """
    # Validate limit bounds
    try:
        if limit is None:
            limit = 100
        limit = int(limit)
    except Exception:
        raise_http_error(400, "invalid_parameter", "limit must be an integer")

    if limit <= 0:
        raise_http_error(400, "invalid_parameter", "limit must be > 0")
    if limit > 1000:
        raise_http_error(400, "invalid_parameter", "limit must be <= 1000")

    # Resolve settings (prefer factory-provided Settings on app.state)
    settings = getattr(request.app.state, "settings", None) or get_settings()
    # Allow tests to override LOG_DIR on settings; default to current directory.
    log_dir = getattr(settings, "LOG_DIR", ".")

    # Filename pattern: by convention tests/log rotation use "app.log" / "app.log.*"
    filename_pattern = "app.log"

    try:
        entries = tail_json_logs(log_dir, filename_pattern, limit=limit, level=level)
    except Exception:
        # Increment metrics for read failures if available, then return sanitized 500 envelope.
        try:
            inc_error("log_read")
        except Exception:
            pass
        raise_http_error(500, "log_read_failed", "failed to read logs")

    return entries


@admin_router.get("/predict-logs", response_model=schemas.PredictLogListResponse, operation_id="admin_predict_logs", tags=["admin"])
def list_predict_logs(
    request: Request,
    limit: int = 100,
    cursor: Optional[str] = None,
    dep: None = Depends(auth_mod.require_admin),
):
    _, log_dir = _ensure_predict_logging_enabled(request)

    try:
        limit = int(limit)
    except Exception:
        raise_http_error(400, "invalid_parameter", "limit must be an integer")
    if limit <= 0:
        raise_http_error(400, "invalid_parameter", "limit must be > 0")
    if limit > 1000:
        raise_http_error(400, "invalid_parameter", "limit must be <= 1000")

    cursor_dt: Optional[datetime] = None
    if cursor:
        try:
            cursor_dt = datetime.fromisoformat(cursor)
        except Exception:
            raise_http_error(400, "invalid_parameter", "cursor must be ISO-8601 timestamp")

    files = _iter_predict_log_files(log_dir, reverse=True)
    entries: List[schemas.PredictLogEntry] = []

    for path in files:
        try:
            for line in _iter_jsonl_reverse(path):
                try:
                    data = json.loads(line)
                except Exception:
                    try:
                        inc_error("predict_log_read")
                    except Exception:
                        pass
                    continue

                ts_str = data.get("timestamp")
                if not ts_str:
                    continue
                try:
                    ts_val = datetime.fromisoformat(ts_str)
                except Exception:
                    continue
                if cursor_dt and ts_val >= cursor_dt:
                    continue

                try:
                    entry = schemas.PredictLogEntry(
                        timestamp=ts_val,
                        request_id=str(data.get("request_id", "")),
                        client_ip=data.get("client_ip"),
                        forwarded_for=data.get("forwarded_for"),
                        model_id=data.get("model_id"),
                        backend=data.get("backend"),
                        status_code=int(data.get("status_code", 0)),
                        latency_ms=float(data.get("latency_ms", 0.0)),
                        input_sha256=str(data.get("input_sha256", "")),
                        input_preview=data.get("input_preview"),
                        error_code=data.get("error_code"),
                        response_size=int(data.get("response_size", 0)),
                    )
                except Exception:
                    continue

                entries.append(entry)
                if len(entries) >= limit + 1:
                    break
        except Exception:
            try:
                inc_error("predict_log_read")
            except Exception:
                pass
        if len(entries) >= limit + 1:
            break

    has_more = False
    next_cursor: Optional[str] = None
    if len(entries) > limit:
        has_more = True
        overflow = entries[limit]
        next_cursor = overflow.timestamp.isoformat()
    entries = entries[:limit]

    return schemas.PredictLogListResponse(entries=entries, next_cursor=next_cursor, has_more=has_more)


@admin_router.get(
    "/predict-logs/export",
    operation_id="admin_export_predict_logs",
    tags=["admin"],
)
def export_predict_logs(
    request: Request,
    start: Optional[str] = None,
    end: Optional[str] = None,
    dep: None = Depends(auth_mod.require_admin),
):
    _, log_dir = _ensure_predict_logging_enabled(request)

    start_dt: Optional[datetime] = None
    end_dt: Optional[datetime] = None
    if start:
        try:
            start_dt = datetime.fromisoformat(start)
        except Exception:
            raise_http_error(400, "invalid_parameter", "start must be ISO-8601 timestamp")
    if end:
        try:
            end_dt = datetime.fromisoformat(end)
        except Exception:
            raise_http_error(400, "invalid_parameter", "end must be ISO-8601 timestamp")
    if start_dt and end_dt and start_dt > end_dt:
        raise_http_error(400, "invalid_parameter", "start must be before end")

    files = _iter_predict_log_files(log_dir, reverse=False)

    def _iter() -> Iterator[bytes]:
        for path in files:
            try:
                with path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        raw = line.strip()
                        if not raw:
                            continue
                        try:
                            data = json.loads(raw)
                        except Exception:
                            try:
                                inc_error("predict_log_read")
                            except Exception:
                                pass
                            continue
                        ts_str = data.get("timestamp")
                        if not ts_str:
                            continue
                        try:
                            ts_val = datetime.fromisoformat(ts_str)
                        except Exception:
                            continue
                        if start_dt and ts_val < start_dt:
                            continue
                        if end_dt and ts_val > end_dt:
                            continue
                        yield (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")
            except Exception:
                try:
                    inc_error("predict_log_read")
                except Exception:
                    pass
                continue

    headers = {"Content-Disposition": "attachment; filename=predict-logs.ndjson"}
    return StreamingResponse(_iter(), media_type="application/x-ndjson", headers=headers)


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _is_current_pointing_to(version_dir: str, settings) -> bool:
    """
    Determine whether the model current pointer points to the given version_dir.
    """
    current = os.path.join(settings.MODEL_STORAGE_PATH, os.path.basename(os.path.dirname(version_dir)), "current")
    if not os.path.exists(current):
        return False
    try:
        # If symlink, readlink; else read small file containing path
        if os.path.islink(current):
            target = os.readlink(current)
            return os.path.abspath(target) == os.path.abspath(version_dir)
        else:
            with open(current, "r", encoding="utf-8") as fh:
                content = fh.read().strip()
            return os.path.abspath(content) == os.path.abspath(version_dir)
    except Exception:
        return False


@admin_router.get("/models", response_model=List[schemas.ModelItem], operation_id="admin_list_models", tags=["admin"])
def list_models(
    request: Request,
    dep: None = Depends(auth_mod.require_admin),
    settings: Settings = Depends(_resolve_settings),
):
    """
    List available model bundles (one entry per stored archive/version).
    """
    base = settings.MODEL_STORAGE_PATH
    archives_dir = os.path.join(base, "archives")
    items = []

    if not os.path.isdir(archives_dir):
        return items

    for fn in sorted(os.listdir(archives_dir)):
        if not fn.lower().endswith(".zip"):
            continue
        path = os.path.join(archives_dir, fn)
        # Expect filename <model_id>-<sha>.zip
        name = os.path.basename(fn)
        try:
            stem = name[:-4]
            model_id_part, sha_part = stem.rsplit("-", 1)
            model_id = model_id_part
            checksum = sha_part
        except Exception:
            # fallback: use filename stem
            model_id = stem
            checksum = ""
        size = os.path.getsize(path)
        uploaded_at = datetime.fromtimestamp(os.path.getmtime(path), timezone.utc)
        # Determine version dir if exists
        version_dir = os.path.join(base, model_id, checksum) if checksum else None
        backend = settings.MODEL_BACKEND
        is_active = False
        notes = None
        if version_dir and os.path.isdir(version_dir):
            vjson = _read_json(os.path.join(version_dir, "validation.json"))
            if vjson:
                manifest_json = _read_json(os.path.join(version_dir, "manifest.json"))
                if manifest_json:
                    backend = manifest_json.get("backend") or backend
                notes = None
                if not vjson.get("validated", False):
                    notes = "; ".join(vjson.get("errors", []))
            is_active = _is_current_pointing_to(version_dir, settings)
        items.append(
            {
                "id": model_id,
                "backend": backend if backend in ("onnx", "hf") else settings.MODEL_BACKEND,
                "size": size,
                "checksum": checksum,
                "is_active": is_active,
                "uploaded_at": uploaded_at,
                "notes": notes,
            }
        )
    return items


@admin_router.post("/models/upload", operation_id="admin_upload_model", tags=["admin"])
def upload_model(
    request: Request,
    file: UploadFile = File(...),
    dep: None = Depends(auth_mod.require_admin),
    settings: Settings = Depends(_resolve_settings),
):
    """
    Accept multipart zip upload. Enforce MAX_UPLOAD_MB and .zip extension.
    Stores archive, extracts, validates (smoke runtime), and returns meta.

    OpenAPI multipart example: form field `file` with `.zip` archive.
    Example response:
      {"model_id": "model-abc", "checksum": "sha256:deadbeef", "validated": true}
    """
    # Basic mime/extension check (filename is authoritative for now)
    filename = getattr(file, "filename", "") or ""
    if not filename.lower().endswith(".zip"):
        try:
            inc_error("upload_mime")
        except Exception:
            pass
        raise_http_error(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "unsupported_media_type", "expected zip archive (.zip)")

    try:
        # stream file content to loader.store_zip which handles max-size checks
        meta = model_loader.store_zip(file.file, filename, settings=settings)
    except model_loader.UploadError as exc:
        msg = str(exc)
        # Map size-related to 413, other upload errors to 400
        if "exceeds configured MAX_UPLOAD_MB" in msg:
            try:
                inc_error("upload_too_large")
            except Exception:
                pass
            raise_http_error(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "upload_too_large", msg)
        try:
            inc_error("upload")
        except Exception:
            pass
        raise_http_error(status.HTTP_400_BAD_REQUEST, "upload_failed", msg)
    except Exception as exc:
        try:
            inc_error("upload")
        except Exception:
            pass
        raise_http_error(status.HTTP_500_INTERNAL_SERVER_ERROR, "upload_failed", str(exc))

    # Attempt extraction and validation
    try:
        version_dir = model_loader.extract(meta["zip_path"], settings=settings)
    except model_loader.BundleValidationError as exc:
        try:
            inc_error("extract_failed")
        except Exception:
            pass
        raise_http_error(status.HTTP_400_BAD_REQUEST, "extract_failed", str(exc))
    except Exception as exc:
        try:
            inc_error("extract_failed")
        except Exception:
            pass
        raise_http_error(status.HTTP_500_INTERNAL_SERVER_ERROR, "extract_failed", str(exc))

    # Validate using default runtime factory from runtime_manager
    try:
        backend = getattr(settings, "MODEL_BACKEND", "onnx")
        validation = model_loader.validate(
            version_dir,
            runtime_factory=lambda vd, labels: runtime_manager._runtime_factory(backend, vd, labels),
            settings=settings,
        )
    except Exception as exc:
        try:
            inc_error("validation_failed")
        except Exception:
            pass
        raise_http_error(status.HTTP_500_INTERNAL_SERVER_ERROR, "validation_failed", str(exc))

    return {"model_id": validation.model_id, "checksum": validation.checksum, "validated": validation.validated}


@admin_router.post("/models/activate", response_model=schemas.ActivateAccepted, operation_id="admin_activate_model", tags=["admin"])
def activate_model_request(
    request: Request,
    payload: schemas.ActivateRequest = Body(...),
    dep: None = Depends(auth_mod.require_admin),
    settings: Settings = Depends(_resolve_settings),
):
    """
    Enqueue background activation (warmup + atomic swap) for the latest version of the model_id.
    Returns accepted response immediately with state "warming".
    """
    model_id = payload.model_id

    # Find latest version directory for model_id
    try:
        base_path = Path(settings.MODEL_STORAGE_PATH).resolve(strict=False)
    except FileNotFoundError:
        raise_http_error(status.HTTP_404_NOT_FOUND, "not_found", "model not found")
    try:
        model_path = (base_path / model_id).resolve(strict=False)
        model_path.relative_to(base_path)
    except (OSError, ValueError):
        raise_http_error(status.HTTP_404_NOT_FOUND, "not_found", "model not found")
    if not model_path.is_dir():
        raise_http_error(status.HTTP_404_NOT_FOUND, "not_found", "model not found")

    # Choose latest version directory (skip 'current')
    candidates: List[Path] = []
    for entry in model_path.iterdir():
        if entry.name == "current":
            continue
        if entry.is_dir():
            candidates.append(entry)
    if not candidates:
        raise_http_error(status.HTTP_404_NOT_FOUND, "not_found", "no versions available for model")

    # Pick most recently modified
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    version_dir = str(candidates[0])

    # Read manifest/labels to get backend and labels
    manifest = _read_json(os.path.join(version_dir, "manifest.json")) or {}
    labels = _read_json(os.path.join(version_dir, "labels.json")) or []
    backend = manifest.get("backend") or settings.MODEL_BACKEND

    # Enqueue activation via runtime_manager
    try:
        res = runtime_manager.activate_model(model_id, version_dir, backend, labels if isinstance(labels, list) else [])
    except Exception as exc:
        try:
            inc_error("activation")
        except Exception:
            pass
        raise_http_error(status.HTTP_500_INTERNAL_SERVER_ERROR, "activation_failed", str(exc))

    # Expect res to be {"accepted": True, "state": "warming"} (or failed)
    if not res.get("accepted", False):
        raise_http_error(status.HTTP_500_INTERNAL_SERVER_ERROR, "activation_failed", "; ".join(res.get("errors", ["unknown"])))
    return {"accepted": True, "state": "warming"}


@admin_router.get("/models/{model_id}/status", response_model=schemas.ModelStatus, operation_id="admin_model_status", tags=["admin"])
def model_status(model_id: str, dep: None = Depends(auth_mod.require_admin)):
    """
    Query activation/warmup status for a given model id.
    """
    st = runtime_manager.get_model_status(model_id)
    # Normalize state values to allowed literals in schema
    state = st.get("state") or "failed"
    if state not in {"ready", "warming", "failed"}:
        state = "failed"
    errors = st.get("errors") or []
    activated_at = st.get("activated_at")
    return {"state": state, "errors": errors, "activated_at": activated_at}


@admin_router.delete("/models/{model_id}", operation_id="admin_delete_model", tags=["admin"])
def delete_model(
    request: Request,
    model_id: str,
    checksum: Optional[str] = None,
    dep: None = Depends(auth_mod.require_admin),
    settings: Settings = Depends(_resolve_settings),
):
    """
    Delete a model version (by checksum) or all non-active versions for a model_id.
    Returns 200 on success. If the model/version is active, return 409 Conflict.
    """
    base = settings.MODEL_STORAGE_PATH
    model_dir = os.path.join(base, model_id)
    if not os.path.isdir(model_dir):
        raise_http_error(status.HTTP_404_NOT_FOUND, "not_found", "model not found")

    # If active, refuse
    status_obj = runtime_manager.get_model_status(model_id)
    if status_obj.get("state") == "ready":
        # also ensure this ready model is indeed the active runtime
        active_rt = runtime_manager.get_active_runtime()
        try:
            if active_rt and getattr(active_rt, "model_id", None) == model_id:
                raise_http_error(status.HTTP_409_CONFLICT, "active_model", "cannot delete active model")
        except Exception:
            # If any error determining active runtime, be conservative and refuse
            raise_http_error(status.HTTP_409_CONFLICT, "active_model", "cannot delete active model")

    deleted = []
    errors = []

    def _delete_version(p: str):
        try:
            # Remove version dir if exists
            if os.path.isdir(p):
                # ensure not the current pointer
                if _is_current_pointing_to(p, settings):
                    errors.append("version is active")
                    return
                import shutil

                try:
                    shutil.rmtree(p, ignore_errors=True)
                except Exception:
                    pass
                deleted.append(p)
            # Also remove corresponding archive if present
            arch = os.path.join(base, "archives", f"{model_id}-{os.path.basename(p)}.zip")
            if os.path.exists(arch):
                try:
                    os.remove(arch)
                except Exception:
                    pass
        except Exception as exc:
            errors.append(str(exc))

    if checksum:
        version_dir = os.path.join(model_dir, checksum)
        if not os.path.isdir(version_dir):
            raise_http_error(status.HTTP_404_NOT_FOUND, "not_found", "version not found")
        _delete_version(version_dir)
    else:
        # delete all non-current version directories
        for entry in os.listdir(model_dir):
            if entry == "current":
                continue
            p = os.path.join(model_dir, entry)
            if os.path.isdir(p):
                _delete_version(p)

    if errors:
        try:
            inc_error("delete_failed")
        except Exception:
            pass
        raise_http_error(status.HTTP_500_INTERNAL_SERVER_ERROR, "delete_failed", "; ".join(errors))
    return {"ok": True}

# Admin test-predict endpoint (protected)
@admin_router.post("/test-predict", response_model=schemas.TestPredictResponse, operation_id="admin_test_predict")
async def admin_test_predict(payload: schemas.TestPredictRequest = Body(...), request: Request = None, dep: None = Depends(auth_mod.require_admin)):
    """
    Protected admin endpoint to run a test prediction against the active runtime.

    Returns spans plus telemetry: latency_ms, model_id, backend.
    Supports small debug payload when enabled by settings.ALLOW_DEBUG_IN_ADMIN.
    """
    # Prefer Settings instance attached to the app by create_app; fallback to global get_settings()
    settings = getattr(request.app.state, "settings", None) or get_settings()

    # Use validated payload from Pydantic model
    raw_input = payload.input or ""
    if raw_input is None:
        raw_input = ""
    if not isinstance(raw_input, str):
        raise_http_error(400, "invalid_request", "'input' must be a string")

    text = raw_input.strip()

    # Empty input -> return empty spans with zero latency
    if text == "":
        return {"spans": [], "latency_ms": 0.0, "model_id": None, "backend": None}

    # Enforce MAX_INPUT_LEN explicitly to return 413 (payload too large)
    max_len = getattr(settings, "MAX_INPUT_LEN", 4096)
    if len(text) > int(max_len):
        raise_http_error(413, "input_too_long", f"input length must be <= {max_len}")

    # Capture debug preference from payload (used later)
    try:
        want_debug = bool(payload.debug)
    except Exception:
        want_debug = False

    # Resolve runtime
    start = time.perf_counter()
    runtime = runtime_manager.get_active_runtime()
    if runtime is None or (hasattr(runtime, "ready") and not getattr(runtime, "ready", True)):
        raise_http_error(503, "runtime_unavailable", "model runtime is not available")

    # perform prediction and map runtime errors to consistent envelopes
    timeout_ms = int(getattr(settings, "PREDICT_TIMEOUT_MS", 5000))
    timeout_s = timeout_ms / 1000.0
    predict_fn = getattr(runtime, "predict")

    async def _invoke_predict() -> List:
        # Support both async and sync predict implementations within a single timeout.
        if inspect.iscoroutinefunction(predict_fn):
            return await predict_fn(text, timeout_ms)
        result = await asyncio.to_thread(predict_fn, text, timeout_ms)
        if inspect.isawaitable(result):
            return await result
        return result

    try:
        tokens = await asyncio.wait_for(_invoke_predict(), timeout=timeout_s)
    except Exception as exc:
        # Map runtime exceptions to consistent error envelopes, but use admin-specific error counters
        from app.model.runtime import RuntimeNotReady, InferenceTimeout, InferenceError

        if isinstance(exc, asyncio.TimeoutError):
            exc = InferenceTimeout("prediction timed out")
        try:
            from app.core import metrics as metrics_core
            # record whatever elapsed we have
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            metrics_core.observe_predict_latency(getattr(runtime, "model_id", None), elapsed_ms)
            metrics_core.inc_error("test_predict")
        except Exception:
            pass

        if isinstance(exc, RuntimeNotReady):
            raise_http_error(503, "runtime_not_ready", "model runtime not ready")
        if isinstance(exc, InferenceTimeout):
            # Admin route maps timeout -> 504 Gateway Timeout (per requirements)
            raise_http_error(504, "predict_timeout", "inference timed out")
        # generic inference error
        raise_http_error(500, "inference_error", "inference failed")

    # Record latency and observe metrics
    latency_ms = (time.perf_counter() - start) * 1000.0
    try:
        from app.core import metrics as metrics_core
        metrics_core.observe_predict_latency(getattr(runtime, "model_id", None), latency_ms)
    except Exception:
        pass

    # Convert runtime TokenLabel -> postprocess.TokenLabel (string label)
    try:
        from app.model.postprocess import token_labels_to_spans, TokenLabel as PostTokenLabel
    except Exception:
        # If postprocess import fails: return sanitized error
        try:
            from app.core import metrics as metrics_core2
            metrics_core2.inc_error("test_predict")
        except Exception:
            pass
        raise_http_error(500, "postprocess_unavailable", "postprocessing unavailable")

    post_tokens: List[PostTokenLabel] = []
    for t in tokens:
        lbl = getattr(t, "label", None)
        if hasattr(lbl, "value"):
            label_str = lbl.value
        else:
            label_str = str(lbl)
        post_tokens.append(
            PostTokenLabel(
                text=getattr(t, "text", ""),
                start=int(getattr(t, "start", 0)),
                end=int(getattr(t, "end", 0)),
                label=label_str,
            )
        )

    spans = token_labels_to_spans(post_tokens, source_text=text)
    result_spans = [schemas.Span(start_index=s.start_index, end_index=s.end_index, entity=s.entity) for s in spans]

    model_id = getattr(runtime, "model_id", None)
    backend = getattr(runtime, "backend", getattr(runtime, "name", None))

    # Build debug payload if requested and allowed by settings
    debug_payload = None
    # want_debug is computed from payload earlier and preserved here

    # Determine whether debug output is allowed.
    # Prefer explicit setting on the resolved Settings object but also accept
    # a test-friendly flag placed on the ASGI app state (used in tests).
    try:
        allow_debug = bool(getattr(settings, "ALLOW_DEBUG_IN_ADMIN", False)) or bool(getattr(request.app.state, "ALLOW_DEBUG_IN_ADMIN", False))
    except Exception:
        allow_debug = False
    if want_debug and allow_debug:
        # Small, safe debug summary: token labels (truncated) and counts; avoid raw logits/large arrays.
        try:
            max_tokens = 50
            tok_summary = []
            for i, pt in enumerate(post_tokens):
                if i >= max_tokens:
                    break
                tok_summary.append({"text": pt.text, "start": pt.start, "end": pt.end, "label": pt.label})
            debug_payload = {"token_labels": tok_summary, "token_count": len(post_tokens)}
        except Exception:
            debug_payload = {"note": "debug_unavailable"}

    # Structured logging for observability (request_id provided by middleware)
    try:
        from app.core.logging import get_logger
        logger = get_logger(__name__)
        request_id = getattr(request.state, "request_id", None)
        logger.info(
            "admin_test_predict",
            extra={
                "request_id": request_id,
                "latency_ms": round(latency_ms, 3),
                "model_id": model_id,
                "backend": backend,
                "status": "ok",
            },
        )
    except Exception:
        pass

    resp = {"spans": result_spans, "latency_ms": float(latency_ms), "model_id": model_id, "backend": backend}
    if debug_payload is not None:
        resp["debug"] = debug_payload
    return resp


# Admin submission endpoint: accept CSV and stream back predictions as submission.csv
@admin_router.post("/submission", operation_id="admin_submission", tags=["admin"])
async def admin_submission(request: Request, file: UploadFile = File(...), dep: None = Depends(auth_mod.require_admin)):
    """
    Accept multipart file upload (form field 'file') with CSV containing columns:
      id;search_query

    Example CSV:
      id;search_query
      1;молоко 1л
      2;йогурт 0.5л

    Streams back a CSV attachment `submission.csv` with columns:
      id;prediction;error

    The implementation performs lightweight pre-validation of header and file size and
    then delegates streaming processing to app.services.submissions.stream_submission_csv.
    """
    settings = getattr(request.app.state, "settings", None) or get_settings()

    # Lightweight header validation: read the first line and validate columns before starting stream
    import csv as _csv
    try:
        # Attempt to read a single header line from the underlying file object.
        # Use synchronous file operations on UploadFile.file (usually SpooledTemporaryFile).
        raw_header = file.file.readline()
        if isinstance(raw_header, bytes):
            header_line = raw_header.decode("utf-8", errors="replace")
        else:
            header_line = str(raw_header)

        delimiter = ";" if ";" in header_line else ","
        headers = next(_csv.reader([header_line], delimiter=delimiter))
        # Import validator from service (local import to reduce top-level imports)
        from app.services.submissions import validate_csv_schema  # type: ignore

        ok, err_msg, example = validate_csv_schema(headers)
        if not ok:
            raise_http_error(400, "invalid_csv", f"{err_msg}; example:\n{example}")
    except Exception as exc:
        # If the helper raised a HTTPException it will propagate; otherwise map to invalid_csv
        from fastapi import HTTPException as _HTTPException  # local alias
        if isinstance(exc, _HTTPException):
            raise
        raise_http_error(400, "invalid_csv", "failed to parse CSV header")
    finally:
        # Reset file pointer to start so streaming reads full content
        try:
            file.file.seek(0)
        except Exception:
            pass

    # Enforce MAX_UPLOAD_MB if possible (best-effort)
    try:
        try:
            file.file.seek(0, os.SEEK_END)
            size = file.file.tell()
            file.file.seek(0)
        except Exception:
            size = None
        if size is not None:
            max_bytes = int(getattr(settings, "MAX_UPLOAD_MB", 100)) * 1024 * 1024
            if size > max_bytes:
                try:
                    inc_error("upload_too_large")
                except Exception:
                    pass
                raise_http_error(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "upload_too_large", f"file exceeds configured MAX_UPLOAD_MB ({settings.MAX_UPLOAD_MB})")
    except Exception:
        # best-effort: do not fail if size check cannot be performed
        pass

    # Use underlying file stream for streaming processing to avoid buffering entire file in memory.
    try:
        file.file.seek(0)
        raw_data = file.file.read()
    except Exception:
        raw_data = await file.read()
    if not isinstance(raw_data, (bytes, bytearray)):
        raw_data = str(raw_data or "").encode("utf-8")
    input_buf = io.BytesIO(raw_data)
    input_buf.seek(0)

    from app.services.submissions import stream_submission_csv  # type: ignore
    generator = stream_submission_csv(input_buf, runtime_manager, settings)

    from fastapi.responses import StreamingResponse
    headers_out = {"Content-Disposition": 'attachment; filename="submission.csv"'}
    return StreamingResponse(generator, media_type="text/csv", headers=headers_out)
