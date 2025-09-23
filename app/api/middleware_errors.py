from __future__ import annotations

import logging
from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from fastapi import HTTPException as FastAPIHTTPException
from fastapi.responses import JSONResponse
from starlette import status

from app.api.errors import error_response
from app.core.logging import get_logger
from app.core.metrics import inc_error

# Domain/runtime exceptions
try:
    from app.model.runtime import RuntimeNotReady, InferenceTimeout, InferenceError  # type: ignore
except Exception:  # pragma: no cover - defensive import
    RuntimeNotReady = InferenceTimeout = InferenceError = Exception  # type: ignore

# Upload-related exception from loader
try:
    from app.model.loader import UploadError  # type: ignore
except Exception:
    UploadError = Exception  # type: ignore

# Optional app-level auth/rate limit exceptions (provide simple placeholders if not present)
try:
    from app.api.exceptions import AuthError, Unauthorized, RateLimitError  # type: ignore
except Exception:  # pragma: no cover
    class AuthError(Exception): ...
    class Unauthorized(Exception): ...
    class RateLimitError(Exception): ...


_logger = get_logger(__name__)


def _request_id_from(request: Request) -> str | None:
    try:
        return getattr(request.state, "request_id", None)
    except Exception:
        return None


async def _handle_validation_error(request: Request, exc: Any):
    """
    Map Pydantic/FastAPI validation errors -> 400 validation_error
    """
    req_id = _request_id_from(request)
    try:
        inc_error("validation_error")
    except Exception:
        pass
    status_code = status.HTTP_400_BAD_REQUEST
    code = "validation_error"
    message = "validation_failed"
    try:
        from fastapi.exceptions import RequestValidationError

        if isinstance(exc, RequestValidationError):
            for err in exc.errors():
                errmsg = str(err.get("msg", ""))
                if "input length must be <=" in errmsg:
                    status_code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
                    code = "input_too_long"
                    message = errmsg
                    break
    except Exception:
        pass
    _logger.info(code, extra={"request_id": req_id, "path": request.url.path, "method": request.method})
    return error_response(code, message, status_code)


async def _handle_upload_error(request: Request, exc: UploadError):
    """
    Map upload errors to 413 (when size-related) or 400 otherwise.
    """
    req_id = _request_id_from(request)
    msg = str(exc) or "upload failed"
    # Heuristic: loader.UploadError messages include 'exceeds configured MAX_UPLOAD_MB' for size errors.
    if "exceeds configured MAX_UPLOAD_MB" in msg or "exceeds configured" in msg:
        code = "upload_too_large"
        status_code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
    else:
        code = "upload_failed"
        status_code = status.HTTP_400_BAD_REQUEST

    try:
        inc_error(code)
    except Exception:
        pass
    _logger.info(code, extra={"request_id": req_id, "path": request.url.path, "method": request.method})
    # For upload-too-large it's acceptable to return the loader message; otherwise return sanitized message.
    message = msg if code == "upload_too_large" else "upload_failed"
    return error_response(code, message, status_code)


async def _handle_auth_error(request: Request, _exc: AuthError):
    req_id = _request_id_from(request)
    try:
        inc_error("unauthenticated")
    except Exception:
        pass
    _logger.info("unauthenticated", extra={"request_id": req_id, "path": request.url.path, "method": request.method})
    return error_response("unauthenticated", "unauthenticated", status.HTTP_401_UNAUTHORIZED)


async def _handle_unauthorized(request: Request, _exc: Unauthorized):
    req_id = _request_id_from(request)
    try:
        inc_error("unauthorized")
    except Exception:
        pass
    _logger.info("unauthorized", extra={"request_id": req_id, "path": request.url.path, "method": request.method})
    return error_response("unauthorized", "forbidden", status.HTTP_403_FORBIDDEN)


async def _handle_rate_limit(request: Request, _exc: RateLimitError):
    req_id = _request_id_from(request)
    try:
        inc_error("rate_limited")
    except Exception:
        pass
    _logger.info("rate_limited", extra={"request_id": req_id, "path": request.url.path, "method": request.method})
    return error_response("rate_limited", "too many requests", status.HTTP_429_TOO_MANY_REQUESTS)


async def _handle_runtime_not_ready(request: Request, _exc: RuntimeNotReady):
    req_id = _request_id_from(request)
    try:
        inc_error("runtime_not_ready")
    except Exception:
        pass
    _logger.info("runtime_not_ready", extra={"request_id": req_id, "path": request.url.path, "method": request.method})
    return error_response("runtime_not_ready", "model runtime not ready", status.HTTP_503_SERVICE_UNAVAILABLE)


async def _handle_inference_timeout(request: Request, _exc: InferenceTimeout):
    req_id = _request_id_from(request)
    try:
        inc_error("predict_timeout")
    except Exception:
        pass
    _logger.info("predict_timeout", extra={"request_id": req_id, "path": request.url.path, "method": request.method})
    # Use 504 for gateway timeout semantics for inference operations
    return error_response("predict_timeout", "inference timed out", status.HTTP_504_GATEWAY_TIMEOUT)


async def _handle_inference_error(request: Request, _exc: InferenceError):
    req_id = _request_id_from(request)
    try:
        inc_error("inference_error")
    except Exception:
        pass
    _logger.info("inference_error", extra={"request_id": req_id, "path": request.url.path, "method": request.method})
    # Map inference implementation errors to 502 Bad Gateway as a sanitized error
    return error_response("inference_error", "inference failed", status.HTTP_502_BAD_GATEWAY)


async def _handle_http_exception(request: Request, exc: FastAPIHTTPException):
    """
    Normalize HTTPException payloads into the standardized envelope.

    If the exception.detail already contains our envelope, return it unchanged;
    otherwise build a sensible envelope based on status code.
    """
    req_id = _request_id_from(request)
    detail = getattr(exc, "detail", None)
    status_code = getattr(exc, "status_code", getattr(exc, "status", 500))

    # If handler raised raise_http_error(detail=make_error(...)), preserve it directly.
    if isinstance(detail, dict) and "error" in detail:
        body = detail
        # increment error type if code present
        try:
            code = detail.get("error", {}).get("code")
            if code:
                inc_error(code)
        except Exception:
            pass
        _logger.info("http_error", extra={"request_id": req_id, "path": request.url.path, "method": request.method, "status": status_code})
        return JSONResponse(status_code=status_code, content=body)

    # Map common status codes to meaningful codes/messages
    mapping = {
        400: ("bad_request", "bad request"),
        401: ("unauthenticated", "unauthenticated"),
        403: ("unauthorized", "forbidden"),
        413: ("upload_too_large", "payload too large"),
        415: ("unsupported_media_type", "unsupported media type"),
        429: ("rate_limited", "too many requests"),
        503: ("service_unavailable", "service unavailable"),
        504: ("gateway_timeout", "gateway timeout"),
        502: ("bad_gateway", "bad gateway"),
    }
    code, message = mapping.get(int(status_code), ("http_error", "http error"))
    try:
        inc_error(code)
    except Exception:
        pass
    _logger.info("http_exception", extra={"request_id": req_id, "path": request.url.path, "method": request.method, "status": status_code})
    return error_response(code, message, int(status_code))


async def _handle_generic_exception(request: Request, _exc: Exception):
    """
    Catch-all for unexpected exceptions. Sanitize response and avoid logging secrets to response or access logs.
    """
    req_id = _request_id_from(request)
    try:
        inc_error("internal_server_error")
    except Exception:
        pass
    # Do not attach exception message/stacktrace to logs that may be exposed in some contexts.
    # Log only identifying context (request_id/path/method) so tests can assert no secrets leaked.
    # Log with exception context to aid debugging of unexpected internal errors.
    _logger.exception("internal_server_error", extra={"request_id": req_id, "path": request.url.path, "method": request.method})
    return error_response("internal_server_error", "internal_server_error", status.HTTP_500_INTERNAL_SERVER_ERROR)


def register_exception_handlers(app):
    """
    Register all application-wide exception handlers on the FastAPI app.
    Call early in app factory (before routers/middleware that rely on handlers).
    """
    # Validation
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(ValidationError, _handle_validation_error)

    # Upload / loader errors
    app.add_exception_handler(UploadError, _handle_upload_error)

    # Auth/rate limit
    app.add_exception_handler(AuthError, _handle_auth_error)
    app.add_exception_handler(Unauthorized, _handle_unauthorized)
    app.add_exception_handler(RateLimitError, _handle_rate_limit)

    # Runtime/inference
    app.add_exception_handler(RuntimeNotReady, _handle_runtime_not_ready)
    app.add_exception_handler(InferenceTimeout, _handle_inference_timeout)
    app.add_exception_handler(InferenceError, _handle_inference_error)

    # FastAPI/Starlette HTTPException (normalizes detail -> envelope)
    app.add_exception_handler(FastAPIHTTPException, _handle_http_exception)

    # Generic fallback
    app.add_exception_handler(Exception, _handle_generic_exception)
