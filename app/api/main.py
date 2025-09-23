"""FastAPI application factory and minimal HTTP API (healthcheck)."""

from __future__ import annotations

import logging
import time
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

from app.core.logging import get_logger, RequestIDMiddleware
from app.core.settings import Settings, get_settings

logger = get_logger(__name__)

_start_time: Optional[float] = None
_ready: bool = True


from app.api.schemas import HealthResponse

from app.core.logging import get_logger, RequestIDMiddleware
from app.core.settings import Settings, get_settings

logger = get_logger(__name__)

_start_time: Optional[float] = None
_ready: bool = True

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

    # Configure OpenAPI and docs URLs based on settings.ENABLE_OPENAPI_UI (dev toggle).
    openapi_url = "/openapi.json"
    docs_url = "/docs" if bool(getattr(settings, "ENABLE_OPENAPI_UI", False)) else None
    redoc_url = "/redoc" if bool(getattr(settings, "ENABLE_OPENAPI_UI", False)) else None

    app = FastAPI(
        title="Hackathon NER Service (MVP)",
        openapi_url=openapi_url,
        docs_url=docs_url,
        redoc_url=redoc_url,
    )
    # Expose the resolved settings on app.state so route handlers and dependencies
    # can prefer the factory-provided Settings instance (useful for tests).
    app.state.settings = settings

    # Register centralized exception handlers early so validation and router errors
    # are normalized into the standardized error envelope.
    try:
        from app.api.middleware_errors import register_exception_handlers  # local import to avoid heavy startup imports
        register_exception_handlers(app)
    except Exception:
        # Do not fail startup if handler registration fails; log for diagnostics.
        logger.exception("failed to register exception handlers")

    # Register RequestID middleware (minimal and async-friendly)
    app.add_middleware(RequestIDMiddleware)

    # Configure CORS for public API
    try:
        from fastapi.middleware.cors import CORSMiddleware

        origins = settings.ALLOWED_ORIGINS or []
        allow_credentials = bool(settings.ALLOW_CORS_CREDENTIALS)
        # If origins contain a wildcard and credentials are requested, this is insecure.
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

        # Log effective CORS configuration (do not include secrets)
        try:
            logger.info(
                "CORS configured",
                extra={"allowed_origins": origins, "allow_credentials": allow_credentials},
            )
        except Exception:
            # Ensure logging issues don't break startup
            logger.debug("CORS configured (logging suppressed)")
    except Exception:
        # If CORS cannot be configured for any reason, continue without failing startup.
        pass

    # Include admin routes (metrics endpoint). TODO: protect with admin dependency.
    from app.api.routes_admin import admin_router  # imported here to avoid import-time overhead
    app.include_router(admin_router)

    # Include public API routes (predict, health)
    try:
        from app.api.routes_public import public_router

        app.include_router(public_router)
    except Exception:
        # Do not fail startup if public router import fails (tests may stub settings)
        pass

    # Import metrics lazily to avoid heavy imports at module import time.
    try:
        from app.core import metrics as metrics_core  # type: ignore
    except Exception:
        metrics_core = None  # type: ignore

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
        except Exception as exc:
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

    @app.on_event("startup")
    async def _on_startup() -> None:
        nonlocal settings
        global _start_time, _ready
        _start_time = time.time()

        # Align health module start markers to the application startup time so
        # health.get_uptime_s() reflects uptime since app start (use monotonic to
        # avoid clock jumps). Keep imports local to avoid heavy import-time cost.
        try:
            from app.core import health as health_mod  # local import
            # Prefer using the setter to align health module start markers with app startup.
            try:
                health_mod.set_start_time(_start_time, time.monotonic())
            except Exception:
                # Fallback to direct assignment for older health modules.
                health_mod.START_TS = _start_time
                health_mod.START_MONO = time.monotonic()
        except Exception:
            # Best-effort: do not fail startup on health module adjustments.
            pass

        # Initialize uptime metric if metrics subsystem is available.
        try:
            # metrics_core is imported in the outer scope earlier in create_app
            if "metrics_core" in locals() and metrics_core is not None:
                try:
                    # Use health_mod if available, otherwise import helper
                    try:
                        uptime_val = health_mod.get_uptime_s()
                    except Exception:
                        from app.core import health as _h
                        uptime_val = _h.get_uptime_s()
                    metrics_core.set_process_uptime(uptime_val)
                except Exception:
                    # metrics updates must not block startup
                    pass
        except Exception:
            pass

        # Mark as ready for the scaffold MVP. In real implementations, readiness
        # would depend on model/backend/resources being healthy.
        _ready = True
        # Log sanitized configuration (do NOT include secrets). Provide request_id as None for
        # startup-time logs so downstream log parsers see a consistent schema.
        try:
            cfg = settings.sanitized_dict()
        except Exception:
            cfg = {}
        logger.info(
            "startup complete",
            extra={
                "model_id": settings.DEFAULT_MODEL_ID or "",
                "backend": settings.MODEL_BACKEND,
                "config": cfg,
                "request_id": None,
            },
        )

    # Health endpoint is provided by the public router (app.api.routes_public.public_router).
    # The public router defines /health and handles readiness. Keeping this placeholder
    # here avoids duplicating route definitions in multiple places.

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


# Expose a default app instance for simple `uvicorn app.api.main:app` usage.
# The provided run command in README uses `create_app` as a factory; exposing
# `app` as well improves interoperability.
try:
    app = create_app()
except Exception:
    # If settings validation fails at import time, bubble up a clear message.
    raise
