"""JSON logger and RequestID middleware for Pyaterochka NER Service."""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

from app.core.settings import get_settings
# Import metrics helpers if available. Use fallbacks at import-time to avoid coupling failures.
try:
    from app.core.metrics import inc_http_request, observe_request_latency, inc_error  # type: ignore
except Exception:
    # Provide no-op fallbacks so middleware continues to function if prometheus_client isn't installed.
    def inc_http_request(path, method, status):  # type: ignore
        return
    def observe_request_latency(path, method, status, latency_ms):  # type: ignore
        return
    def inc_error(err_type):  # type: ignore
        return

# Reuse simple JSON formatter for structured logs


class JsonLogFormatter(logging.Formatter):
    """Format logs as compact JSON lines with a predictable schema."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "msg": record.getMessage(),
            "logger": record.name,
        }
        # include optional helpful fields if present
        for key in ("request_id", "path", "method", "latency_ms", "model_id", "backend", "status"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val

        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)

        # ensure all values are JSON-serializable
        try:
            return json.dumps(payload, ensure_ascii=False)
        except Exception:
            # Fallback to a safe string representation
            payload["msg"] = str(payload.get("msg"))
            return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str = "pyaterochka", level: Optional[int] = None) -> logging.Logger:
    """
    Return a configured logger that emits JSON lines to stdout.

    Params:
        name: logger name
        level: optional logging level (defaults to INFO or environment setting)
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        # already configured
        # Allow caller to override level if provided
        if level is not None:
            logger.setLevel(level)
        return logger

    handler = logging.StreamHandler(stream=sys.stdout)
    formatter = JsonLogFormatter()
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    logger.setLevel(level if level is not None else logging.INFO)
    return logger


def redact(obj: Any, secrets: Iterable[str]) -> Any:
    """
    Return a copy of obj with any string occurrences of secrets masked.

    Supports dict, list, and primitive types. Secrets matching is substring-based.
    """
    if obj is None:
        return obj
    secrets_list = [s for s in secrets if s]
    if not secrets_list:
        return obj

    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            out[k] = redact(v, secrets_list)
        return out
    if isinstance(obj, list):
        return [redact(v, secrets_list) for v in obj]
    if isinstance(obj, str):
        masked = obj
        for s in secrets_list:
            if s in masked:
                masked = masked.replace(s, "[REDACTED]")
        return masked
    # other primitive types
    return obj


class RequestIDMiddleware:
    """
    Minimal ASGI middleware to propagate/generate X-Request-ID, attach it to
    request state for downstream use, measure latency and emit an access log.

    Emits a single access log line per request with fields:
      time, level, msg, request_id, path, method, status, latency_ms, model_id, backend
    """

    def __init__(self, app, header_name: str = "x-request-id", secrets: Optional[List[str]] = None):
        self.app = app
        self.header_name = header_name.lower()
        self.secrets = secrets or []
        # ensure logger is available
        self._logger = get_logger()

    async def __call__(self, scope: dict, receive, send):
        # Only handle HTTP requests
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)

        start = time.perf_counter()

        # Extract incoming request id from headers if present
        request_id = None
        for raw_name, raw_value in scope.get("headers", []):
            try:
                name = raw_name.decode("latin-1").lower()
            except Exception:
                continue
            if name == self.header_name:
                try:
                    request_id = raw_value.decode("latin-1")
                except Exception:
                    request_id = None
                break

        if not request_id:
            request_id = str(uuid.uuid4())

        # Attach to scope state for downstream frameworks (Starlette/FastAPI expose request.state)
        # Normalize scope["state"] to an object that supports attribute access. Tests or other middleware
        # may set scope["state"] to a dict; convert it to SimpleNamespace to maintain compatibility.
        state = scope.get("state")
        if isinstance(state, dict):
            # shallow conversion: preserve existing keys as attributes
            try:
                new_state = SimpleNamespace(**state)
                scope["state"] = new_state
                state = new_state
            except Exception:
                # If conversion fails for any reason, fall back to a fresh namespace
                state = SimpleNamespace()
                scope["state"] = state
        if state is None:
            state = SimpleNamespace()
            scope["state"] = state
        # Prefer attribute assignment; if that fails, attempt dict-style assignment as a last resort.
        try:
            setattr(state, "request_id", request_id)
        except Exception:
            try:
                state["request_id"] = request_id  # type: ignore
            except Exception:
                # give up silently; request_id is best-effort
                pass

        status_code: Optional[int] = None
        method = scope.get("method", "")
        path = scope.get("path", "")

        # Wrap send to inject header and capture response lifecycle
        logged = False

        async def send_wrapper(event: dict):
            nonlocal status_code, logged
            if event.get("type") == "http.response.start":
                status_code = int(event.get("status", 0))
                # ensure headers list exists and append request id header
                headers = event.setdefault("headers", [])
                # header bytes
                headers.append((self.header_name.encode("latin-1"), request_id.encode("latin-1")))
            if event.get("type") == "http.response.body" and not event.get("more_body", False) and not logged:
                # final body chunk — compute latency and emit access log
                latency_ms = int((time.perf_counter() - start) * 1000)
                settings = get_settings()
                extra = {
                    "request_id": request_id,
                    "path": path,
                    "method": method,
                    "status": status_code or 0,
                    "latency_ms": latency_ms,
                    "model_id": settings.DEFAULT_MODEL_ID or "",
                    "backend": settings.MODEL_BACKEND,
                }
                # Record metrics (best-effort; do not raise)
                try:
                    inc_http_request(path, method, str(status_code or 0))
                    observe_request_latency(path, method, str(status_code or 0), latency_ms)
                except Exception:
                    pass
                # redact any sensitive substrings if secrets provided (do not log full headers/body)
                self._logger.info("access", extra=extra)
                logged = True
            await send(event)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            # Log exception with request context and record metrics, then
            # send a sanitized JSON 500 response via ASGI to avoid propagating
            # raw stack traces to the client or outer test harness.
            latency_ms = int((time.perf_counter() - start) * 1000)
            settings = get_settings()
            extra = {
                "request_id": request_id,
                "path": path,
                "method": method,
                "status": 500,
                "latency_ms": latency_ms,
                "model_id": settings.DEFAULT_MODEL_ID or "",
                "backend": settings.MODEL_BACKEND,
            }
            try:
                inc_error("exception")
                inc_http_request(path, method, "500")
                observe_request_latency(path, method, "500", latency_ms)
            except Exception:
                pass
            # Log the exception with stack trace (temporary for debugging tests)
            # NOTE: This is intentionally more verbose during debugging to surface the original traceback.
            self._logger.exception("access_error", extra=extra)
            # Build sanitized JSON body and send directly via ASGI send events.
            try:
                body = {"error": {"code": "internal_server_error", "message": "internal_server_error"}}
                headers = [(b"content-type", b"application/json")]
                await send({"type": "http.response.start", "status": 500, "headers": headers})
                await send(
                    {
                        "type": "http.response.body",
                        "body": json.dumps(body, ensure_ascii=False).encode("utf-8"),
                        "more_body": False,
                    }
                )
            except Exception:
                # If sending fails for any reason, re-raise to avoid masking fatal failures.
                raise
            # Return to complete ASGI response without re-raising the original exception.
            return
