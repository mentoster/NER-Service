"""FastAPI application factory and minimal HTTP API (healthcheck)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from fastapi import FastAPI

from app.core.logging import get_logger, RequestIDMiddleware
from app.core.settings import Settings, get_settings
from app.model.types import Label

logger = get_logger(__name__)

if TYPE_CHECKING:
    from app.services.predict_logging import PredictLogService

_start_time: Optional[float] = None
_ready: bool = True

DEFAULT_STARTUP_ACTIVATION_TIMEOUT_S = 30.0


def _resolve_current_version_dir(base_path: str, model_id: str) -> Optional[Path]:
    """Resolve the current version directory for the given model_id.

    Supports both symlink-based and text-file pointers. Falls back to picking the
    most recently modified child directory when no explicit pointer is available.
    """

    model_root = Path(base_path).expanduser().resolve(strict=False) / model_id
    try:
        current_pointer = model_root / "current"
        if current_pointer.is_symlink():
            try:
                return current_pointer.resolve(strict=True)
            except FileNotFoundError:
                pass

        if current_pointer.is_file():
            try:
                target = current_pointer.read_text(encoding="utf-8").strip()
            except Exception:
                target = ""
            if target:
                target_path = Path(target)
                if not target_path.is_absolute():
                    target_path = current_pointer.parent / target_path
                if target_path.exists():
                    return target_path.resolve()
    except Exception:
        # best-effort; continue to directory scan fallback
        pass

    # Fallback: choose the most recent directory under model_root
    try:
        if not model_root.exists() or not model_root.is_dir():
            return None
        candidates: List[Path] = []
        for child in model_root.iterdir():
            if child.is_dir() and child.name != "archives":
                candidates.append(child)
        if not candidates:
            return None
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0].resolve()
    except Exception:
        return None


def _load_labels_file(version_dir: Path) -> List[str]:
    """Load labels.json if present, normalizing values to BIO Label strings."""

    labels_path = version_dir / "labels.json"
    try:
        data = json.loads(labels_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            normalized: List[str] = []
            for raw in data:
                if isinstance(raw, str):
                    try:
                        normalized.append(Label.from_value(raw).value)
                    except Exception:
                        continue
            return normalized
    except Exception:
        return []
    return []


def _detect_backend(version_dir: Path, fallback_backend: str) -> str:
    """Infer backend from manifest or directory layout; fallback to configured backend."""

    manifest_path = version_dir / "manifest.json"
    backend: Optional[str] = None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(manifest, dict):
            backend = manifest.get("backend")
            if not backend:
                entry = manifest.get("entry")
                if isinstance(entry, dict):
                    backend = entry.get("backend")
    except Exception:
        backend = None

    if backend:
        return str(backend).lower()

    if (version_dir / "onnx").exists():
        return "onnx"
    if (version_dir / "hf").exists():
        return "hf"

    return str(fallback_backend or "onnx").lower()


def create_app(settings: Settings | None = None) -> FastAPI:
    """
    Application factory.

    Args:
        settings: optional Settings instance (constructed by get_settings()).
    Returns:
        FastAPI app instance.
    """
    global _start_time, _ready

    if settings is None:
        settings = get_settings()

    # Ensure logger level matches settings at startup
    logger.setLevel(logging.getLevelName(settings.LOG_LEVEL))
    # Import metrics lazily to avoid heavy imports at module import time.
    try:
        from app.core import metrics as metrics_core  # type: ignore
    except Exception:
        metrics_core = None  # type: ignore

    async def _activate_default_runtime(app: FastAPI) -> Dict[str, Any]:
        from app.model import runtime_manager  # local import to keep module import light

        model_id = getattr(settings, "DEFAULT_MODEL_ID", None)
        activation_info: Dict[str, Any] = {"model_id": model_id, "errors": []}

        if not model_id:
            activation_info["state"] = "skipped"
            return activation_info

        storage_path = getattr(settings, "MODEL_STORAGE_PATH", ".")
        version_dir = _resolve_current_version_dir(storage_path, model_id)
        if version_dir is None:
            activation_info.update({"state": "failed"})
            activation_info["errors"].append("current_pointer_missing")
            logger.warning(
                "default model current pointer missing",
                extra={"model_id": model_id, "storage": storage_path, "request_id": None},
            )
            return activation_info

        labels = _load_labels_file(version_dir)
        backend = _detect_backend(version_dir, settings.MODEL_BACKEND)
        activation_info.update(
            {
                "backend": backend,
                "version_dir": str(version_dir),
                "labels": labels,
            }
        )

        try:
            activation = runtime_manager.activate_model(model_id, str(version_dir), backend, labels)
            activation_info["activation"] = activation

            timeout_s = float(
                getattr(settings, "STARTUP_ACTIVATION_TIMEOUT_S", DEFAULT_STARTUP_ACTIVATION_TIMEOUT_S)
            )
            if timeout_s >= 0:
                status = await runtime_manager.wait_for_activation(model_id, timeout=timeout_s)
                activation_info["runtime_status"] = status
                activation_info["state"] = status.get("state") or activation.get("state")
                if status.get("state") != "ready":
                    errors = status.get("errors")
                    if isinstance(errors, list):
                        activation_info["errors"].extend(errors)
                    elif errors:
                        activation_info["errors"].append(str(errors))
                else:
                    logger.info(
                        "default model activation ready",
                        extra={
                            "model_id": model_id,
                            "version_dir": activation_info.get("version_dir"),
                            "backend": backend,
                            "request_id": None,
                        },
                    )
            else:
                activation_info["state"] = activation.get("state")
        except Exception as exc:  # pragma: no cover - defensive logging
            activation_info["state"] = "failed"
            activation_info["errors"].append(str(exc))
            logger.exception(
                "default model activation failed",
                extra={
                    "model_id": model_id,
                    "version_dir": activation_info.get("version_dir"),
                    "backend": activation_info.get("backend"),
                    "request_id": None,
                },
            )

        if not activation_info.get("state"):
            activation_info["state"] = "unknown"

        return activation_info

    async def _run_activation(app: FastAPI) -> Dict[str, Any]:
        activation_info = await _activate_default_runtime(app)
        app.state.runtime_activation = activation_info
        app.state.runtime_activation_errors = list(activation_info.get("errors", []))
        app.state.runtime_activation_initialized = True
        return activation_info

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal settings
        global _start_time, _ready

        _start_time = time.time()

        health_mod = None
        try:
            from app.core import health as health_mod  # local import

            try:
                health_mod.set_start_time(_start_time, time.monotonic())
            except Exception:
                logger.warning("Failed to initialize health module timing")
                health_mod = None
        except Exception:
            health_mod = None

        if metrics_core is not None:
            try:
                if health_mod is None:
                    from app.core import health as _health_mod  # avoid heavy import unless needed

                    uptime_val = _health_mod.get_uptime_s()
                else:
                    uptime_val = health_mod.get_uptime_s()
                metrics_core.set_process_uptime(uptime_val)
            except Exception:
                pass

        predict_logger = getattr(app.state, "predict_logger", None)
        predict_logger_started = False
        if predict_logger and getattr(predict_logger, "enabled", False):
            try:
                started = await predict_logger.start()
                predict_logger_started = bool(started)
                if predict_logger_started:
                    logger.info(
                        "predict logging service started",
                        extra={
                            "event": "predict_logging_started",
                            "path": getattr(settings, "PREDICT_LOG_DIR", ""),
                            "request_id": None,
                        },
                    )
            except Exception as exc:  # pragma: no cover - defensive logging
                logger.warning(
                    "predict logging start failed",
                    extra={
                        "event": "predict_logging_unavailable",
                        "reason": "start_failed",
                        "error": repr(exc),
                        "request_id": None,
                    },
                )
                app.state.predict_logger = None
                app.state.predict_logging_enabled = False
                app.state.predict_logger_started = False
                predict_logger = None
            else:
                app.state.predict_logging_enabled = predict_logger_started
                app.state.predict_logger_started = predict_logger_started
        else:
            app.state.predict_logging_enabled = False
            app.state.predict_logger_started = False

        activation_task = getattr(app.state, "runtime_activation_task", None)
        if activation_task is not None:
            try:
                activation_info = await activation_task
            except Exception as exc:  # pragma: no cover - defensive logging
                activation_info = {
                    "model_id": getattr(settings, "DEFAULT_MODEL_ID", None),
                    "errors": [str(exc)],
                    "state": "failed",
                }
            finally:
                app.state.runtime_activation_task = None
        else:
            activation_info = await _run_activation(app)

        activation_state = activation_info.get("state")
        if settings.DEFAULT_MODEL_ID:
            _ready = activation_state == "ready"
        else:
            _ready = True

        try:
            cfg = settings.sanitized_dict()
        except Exception:
            cfg = {}

        log_extra: Dict[str, Any] = {
            "model_id": settings.DEFAULT_MODEL_ID or "",
            "backend": settings.MODEL_BACKEND,
            "config": cfg,
            "request_id": None,
            "runtime_activation_state": activation_state,
        }
        if activation_info.get("version_dir"):
            log_extra["version_dir"] = activation_info["version_dir"]
        if activation_info.get("errors"):
            log_extra["runtime_activation_errors"] = activation_info["errors"]

        logger.info("startup complete", extra=log_extra)

        if activation_info.get("errors"):
            logger.warning(
                "default model activation incomplete",
                extra={
                    "model_id": settings.DEFAULT_MODEL_ID or "",
                    "errors": activation_info["errors"],
                    "state": activation_state,
                    "request_id": None,
                },
            )

        try:
            yield
        finally:
            if predict_logger and predict_logger_started:
                try:
                    await predict_logger.shutdown()
                except Exception:  # pragma: no cover - defensive logging
                    logger.warning(
                        "predict logging shutdown failed",
                        extra={"event": "predict_logging_shutdown_failed", "request_id": None},
                    )
                finally:
                    app.state.predict_logger_started = False
                    app.state.predict_logging_enabled = False

    # Configure OpenAPI and docs URLs based on settings.ENABLE_OPENAPI_UI (dev toggle).
    openapi_url = "/openapi.json"
    docs_url = "/docs" if bool(getattr(settings, "ENABLE_OPENAPI_UI", False)) else None
    redoc_url = "/redoc" if bool(getattr(settings, "ENABLE_OPENAPI_UI", False)) else None

    app = FastAPI(
        title="Hackathon NER Service (MVP)",
        openapi_url=openapi_url,
        docs_url=docs_url,
        redoc_url=redoc_url,
        lifespan=lifespan,
    )
    # Expose the resolved settings on app.state so route handlers and dependencies
    # can prefer the factory-provided Settings instance (useful for tests).
    app.state.settings = settings

    predict_logger_service: "PredictLogService | None" = None
    if getattr(settings, "PREDICT_LOGGING_ENABLED", False):
        # Safely obtain and validate the configured directory path without
        # directly accessing attributes that may be absent in some Settings
        # instances used by tests.
        candidate_path = getattr(settings, "PREDICT_LOG_DIR", None)
        # Basic validation: must be a non-empty string
        if not candidate_path or not isinstance(candidate_path, str) or not candidate_path.strip():
            logger.warning(
                "predict logging disabled",
                extra={
                    "event": "predict_logging_unavailable",
                    "reason": "invalid_path",
                    "path": candidate_path or "",
                    "request_id": None,
                },
            )
        else:
            try:
                from app.services.predict_logging import PredictLogService  # local import to avoid startup overhead
            except Exception as exc:  # pragma: no cover - defensive logging
                logger.warning(
                    "predict logging unavailable",
                    extra={
                        "event": "predict_logging_unavailable",
                        "reason": "import_failed",
                        "error": repr(exc),
                        "path": candidate_path,
                        "request_id": None,
                    },
                )
            else:
                # Pass the validated path variable to the service so code does not
                # directly reference settings attributes later on.
                try:
                    candidate = PredictLogService(candidate_path)
                except Exception as exc:  # pragma: no cover - defensive logging
                    logger.warning(
                        "predict logging initialization failed",
                        extra={
                            "event": "predict_logging_unavailable",
                            "reason": "init_failed",
                            "path": candidate_path,
                            "error": repr(exc),
                            "request_id": None,
                        },
                    )
                else:
                    if candidate.enabled:
                        predict_logger_service = candidate
                        logger.info(
                            "predict logging enabled",
                            extra={
                                "event": "predict_logging_enabled",
                                "path": str(candidate_path),
                                "request_id": None,
                            },
                        )
                    else:
                        logger.warning(
                            "predict logging disabled",
                            extra={
                                "event": "predict_logging_unavailable",
                                "reason": "service_disabled",
                                "path": str(candidate_path),
                                "request_id": None,
                            },
                        )
    app.state.predict_logger = predict_logger_service
    app.state.predict_logging_enabled = bool(predict_logger_service)
    app.state.predict_logger_started = False

    # Seed runtime activation state for tests that inspect app.state before startup.
    activation_seed: Dict[str, Any] = {"errors": []}
    model_id = getattr(settings, "DEFAULT_MODEL_ID", None)
    if model_id:
        activation_seed["model_id"] = model_id
        storage_path = getattr(settings, "MODEL_STORAGE_PATH", ".")
        if _resolve_current_version_dir(storage_path, model_id) is None:
            activation_seed["state"] = "failed"
            activation_seed["errors"].append("current_pointer_missing")
        else:
            activation_seed["state"] = "warming"
    else:
        activation_seed["state"] = "skipped"
    app.state.runtime_activation = activation_seed
    app.state.runtime_activation_errors = list(activation_seed.get("errors", []))
    app.state.runtime_activation_initialized = False

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and model_id:
        app.state.runtime_activation_task = loop.create_task(_run_activation(app))
    else:
        app.state.runtime_activation_task = None

    # Register centralized exception handlers early so validation and router errors
    # are normalized into the standardized error envelope.
    try:
        from app.api.middleware_errors import register_exception_handlers  # local import to avoid heavy startup imports

        register_exception_handlers(app)
    except Exception:
        logger.exception("failed to register exception handlers")

    # Register RequestID middleware (minimal and async-friendly)
    app.add_middleware(RequestIDMiddleware)

    # Configure CORS for public API
    try:
        from fastapi.middleware.cors import CORSMiddleware

        origins = settings.ALLOWED_ORIGINS or []
        allow_credentials = bool(settings.ALLOW_CORS_CREDENTIALS)
        if "*" in origins and allow_credentials:
            logger.warning("insecure CORS configuration: wildcard origins with credentials requested; disabling credentials")
            allow_credentials = False

        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=allow_credentials,
            allow_methods=["GET", "POST", "OPTIONS", "DELETE", "PUT", "PATCH"],
            allow_headers=["*"],
            expose_headers=["*"],
            max_age=600,
        )

        try:
            logger.info(
                "CORS configured",
                extra={"allowed_origins": origins, "allow_credentials": allow_credentials},
            )
        except Exception:
            logger.debug("CORS configured (logging suppressed)")
    except Exception:
        pass

    # Include admin routes (metrics endpoint). TODO: protect with admin dependency.
    from app.api.routes_admin import admin_router  # imported here to avoid import-time overhead

    app.include_router(admin_router)

    # Include public API routes (predict, health)
    try:
        from app.api.routes_public import public_router

        app.include_router(public_router)
    except Exception:
        pass

    @app.middleware("http")
    async def _metrics_middleware(request, call_next):
        """
        Simple middleware to measure request latency and increment counters.
        Records:
          - http_requests_total{path,method,status}
          - request_latency_ms{path,method,status}
        Keep labels small to avoid cardinality explosion.
        """
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # If an exception escapes to middleware, count it as 500 and re-raise after metrics.
            latency_ms = (time.perf_counter() - start) * 1000.0
            try:
                if metrics_core is not None:
                    metrics_core.inc_http_request(request.url.path, request.method, "500")
                    metrics_core.observe_request_latency(request.url.path, request.method, "500", latency_ms)
            except Exception:
                pass
            raise

        latency_ms = (time.perf_counter() - start) * 1000.0
        status = str(response.status_code)
        try:
            if metrics_core is not None:
                metrics_core.inc_http_request(request.url.path, request.method, status)
                metrics_core.observe_request_latency(request.url.path, request.method, status, latency_ms)
        except Exception:
            # Metrics must not raise or impact request handling.
            pass
        return response

    # Optionally expose an unauthenticated /metrics endpoint when enabled in settings.
    if settings.ENABLE_PROMETHEUS:
        try:
            from fastapi import Response  # local import to keep top-level lightweight

            @app.get("/metrics")
            def _prometheus_metrics():
                if metrics_core is None:
                    return Response(content=b"", media_type="text/plain; version=0.0.4")
                return Response(content=metrics_core.generate_latest_metrics(), media_type=metrics_core.CONTENT_TYPE_LATEST)
        except Exception:
            # Do not fail app startup if metrics endpoint wiring fails.
            pass

    # Enhance OpenAPI metadata for key operations (non-invasive; best-effort).
    try:
        for route in getattr(app, "routes", []):
            try:
                path = getattr(route, "path", None) or getattr(route, "path_format", None)
                # Predict
                if path == "/api/predict":
                    route.tags = ["predict"]
                    route.summary = "Named-entity prediction"
                    route.description = "Return named-entity spans for input text."
                # Health
                elif path == "/api/health":
                    route.tags = ["health"]
                    route.summary = "Service health and active model"
                    route.description = "Check service readiness and active model status."
                # Admin area: normalize tag and add friendly summaries for common endpoints
                elif isinstance(path, str) and path.startswith("/api/admin"):
                    route.tags = ["admin"]
                    if path == "/api/admin/models":
                        route.summary = "List uploaded model bundles"
                    elif path == "/api/admin/models/upload":
                        route.summary = "Upload new model archive (zip)"
                    elif path == "/api/admin/models/activate":
                        route.summary = "Activate a model version (enqueue)"
                    elif path == "/api/admin/test-predict" or path == "/api/admin/test-predict/":
                        route.summary = "Run a protected test prediction against the active runtime"
                    elif path == "/api/admin/submission":
                        route.summary = "Stream submission CSV and return predictions"
                    elif path == "/api/admin/logs":
                        route.summary = "Retrieve recent JSON log entries (most recent first)"
            except Exception:
                # best-effort only
                continue
    except Exception:
        pass

    return app


def get_predict_logger(app: FastAPI) -> "PredictLogService | None":
    """Helper accessor for the predict logging service attached to app state."""

    return getattr(app.state, "predict_logger", None)


# Expose a default app instance for simple `uvicorn app.api.main:app` usage.
# The provided run command in README uses `create_app` as a factory; exposing
# `app` as well improves interoperability.
app = create_app()
