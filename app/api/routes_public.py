from __future__ import annotations

from typing import List, Optional
from app.model.runtime import RuntimeNotReady, InferenceTimeout, InferenceError
import time
import asyncio
import hashlib
import json
from datetime import datetime
from uuid import uuid4

from fastapi import APIRouter, Request

from app.api import schemas
from app.api.errors import raise_http_error, error_response
from app.core.settings import get_settings
from app.core import metrics
from app.core import health
from app.core.logging import get_logger
from app.model import runtime_manager
from app.model.postprocess import token_labels_to_spans, TokenLabel as PostTokenLabel
from app.model.regex_fallback import detect_fallback, merge_with_model_spans
from app.services.predict_logging import PredictLogRecord

_logger = get_logger(__name__)


def _schedule_predict_log(
    request: Request,
    settings,
    *,
    input_text: str,
    runtime,
    latency_ms: float,
    status_code: int,
    error_code: Optional[str],
    response_size: int,
) -> None:
    service = getattr(request.app.state, "predict_logger", None)
    if service is None or not getattr(request.app.state, "predict_logger_started", False):
        return

    try:
        request_state = getattr(request, "state", None)
        request_id = getattr(request_state, "request_id", None) or str(uuid4())
        client = getattr(request, "client", None)
        client_ip = getattr(client, "host", None) if client else None
        forwarded_for = request.headers.get("x-forwarded-for")

        input_hash = hashlib.sha256(input_text.encode("utf-8")).hexdigest()
        preview: Optional[str] = None
        try:
            if getattr(settings, "PREDICT_LOG_INCLUDE_BODY_PREVIEW", False):
                max_chars = max(0, int(getattr(settings, "PREDICT_LOG_PREVIEW_MAX_CHARS", 0)))
                if max_chars > 0:
                    preview = input_text[:max_chars]
        except Exception:
            preview = None

        model_id = getattr(runtime, "model_id", None) if runtime is not None else getattr(settings, "DEFAULT_MODEL_ID", None)
        backend = getattr(runtime, "backend", None) if runtime is not None else getattr(settings, "MODEL_BACKEND", None)

        record = PredictLogRecord(
            timestamp=datetime.utcnow(),
            request_id=str(request_id),
            client_ip=client_ip,
            forwarded_for=forwarded_for,
            input_sha256=input_hash,
            input_preview=preview,
            model_id=model_id,
            backend=backend,
            latency_ms=float(latency_ms),
            status_code=int(status_code),
            error_code=error_code,
            response_size=int(response_size),
        )
    except Exception:
        return

    try:
        asyncio.create_task(service.enqueue(record))
    except Exception:
        # logging must not impact request handling
        pass


# Public router exported for inclusion in app factory
public_router = APIRouter()


@public_router.post("/api/predict", operation_id="predict", tags=["Public"])
async def predict(payload: schemas.PredictRequest, request: Request):
    """
    Public prediction endpoint.

    Example request:
      {"input": "молоко 1л"}
    Example response:
      [{"start_index": 0, "end_index": 6, "entity": "B-TYPE"}]

    Behavior:
      - Accepts JSON body with {"input": "<text>"} (trimmed).
      - Empty / whitespace-only -> return [] with 200.
      - Enforces MAX_INPUT_LEN via model validators.
      - Uses active runtime to run inference; returns 503 if no runtime or not ready.
      - Postprocesses token labels -> spans and optionally applies regex fallback.
      - Observes predict latency metric.
    """
    settings = getattr(request.app.state, "settings", get_settings())
    raw_input = payload.input
    text = raw_input if isinstance(raw_input, str) else ("" if raw_input is None else str(raw_input))
    text = text.strip()
    start = time.perf_counter()

    def log_predict(
        status_code: int,
        error_code: Optional[str],
        response_bytes: int,
        runtime_ref,
        latency_override: Optional[float] = None,
    ) -> None:
        try:
            latency_ms = latency_override if latency_override is not None else (time.perf_counter() - start) * 1000.0
            _schedule_predict_log(
                request=request,
                settings=settings,
                input_text=text,
                runtime=runtime_ref,
                latency_ms=latency_ms,
                status_code=status_code,
                error_code=error_code,
                response_size=response_bytes,
            )
        except Exception:
            # logging must never disrupt request handling
            pass

    if not isinstance(raw_input, str):
        error_body = {"error": {"code": "invalid_request", "message": "'input' must be a string"}}
        response_bytes = len(json.dumps(error_body, ensure_ascii=False).encode("utf-8"))
        log_predict(400, "invalid_request", response_bytes, runtime_ref=None)
        raise_http_error(400, "invalid_request", "'input' must be a string")

    if text == "":
        response_bytes = len(json.dumps([], ensure_ascii=False).encode("utf-8"))
        log_predict(200, None, response_bytes, runtime_ref=None)
        return []

    max_len = getattr(settings, "MAX_INPUT_LEN", 4096)
    if len(text) > int(max_len):
        error_body = {"error": {"code": "input_too_long", "message": f"input length must be <= {max_len}"}}
        response_bytes = len(json.dumps(error_body, ensure_ascii=False).encode("utf-8"))
        log_predict(413, "input_too_long", response_bytes, runtime_ref=None)
        raise_http_error(413, "input_too_long", f"input length must be <= {max_len}")

    runtime = runtime_manager.get_active_runtime()
    if runtime is None or (hasattr(runtime, "ready") and not getattr(runtime, "ready", True)):
        response = error_response("runtime_unavailable", "model runtime is not available", 503)
        response_bytes = len(getattr(response, "body", b"") or b"")
        log_predict(503, "runtime_unavailable", response_bytes, runtime_ref=runtime)
        return response

    try:
        timeout_ms = int(getattr(settings, "PREDICT_TIMEOUT_MS", 5000))
        timeout_s = timeout_ms / 1000.0
        import inspect as _inspect

        pred_fn = getattr(runtime, "predict")
        if _inspect.iscoroutinefunction(pred_fn):
            result = await asyncio.wait_for(pred_fn(text, timeout_ms), timeout=timeout_s)
        else:
            result = await asyncio.wait_for(asyncio.to_thread(pred_fn, text, timeout_ms), timeout=timeout_s)

        if _inspect.isawaitable(result):
            tokens = await asyncio.wait_for(result, timeout=timeout_s)
        else:
            tokens = result
    except Exception as exc:
        try:
            _logger.exception(
                "predict handler caught exception",
                extra={"exc_type": type(exc).__name__, "exc": repr(exc)},
            )
        except Exception:
            pass

    # runtime-specific exceptions imported at module level

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        try:
            metrics.observe_predict_latency(getattr(runtime, "model_id", None), elapsed_ms)
        except Exception:
            pass

        try:
            from app.core.metrics import inc_error as _inc_error
        except Exception:
            _inc_error = None

        def respond(code: str, message: str, http_status: int, inc_key: Optional[str] = None):
            if inc_key and _inc_error:
                try:
                    _inc_error(inc_key)
                except Exception:
                    pass
            response = error_response(code, message, http_status)
            response_bytes = len(getattr(response, "body", b"") or b"")
            log_predict(http_status, code, response_bytes, runtime, latency_override=elapsed_ms)
            return response

        try:
            if isinstance(exc, RuntimeNotReady):
                return respond("runtime_not_ready", "model runtime not ready", 503, inc_key="runtime_not_ready")

            import concurrent.futures as _concfut

            timeout_types = (
                InferenceTimeout,
                asyncio.TimeoutError,
                asyncio.CancelledError,
                TimeoutError,
                getattr(_concfut, "TimeoutError", TimeoutError),
            )
            if isinstance(exc, timeout_types):
                return respond("predict_timeout", "inference timed out", 504, inc_key="predict_timeout")

            if isinstance(exc, InferenceError):
                return respond("inference_error", "inference failed", 502, inc_key="inference_error")

            return respond("inference_error", "inference failed", 502, inc_key="inference_error")
        except Exception:
            try:
                _logger.exception("predict handler mapping failed", extra={"orig_exc_type": type(exc).__name__})
            except Exception:
                pass
            fallback_response = error_response("inference_error", "inference failed", 502)
            response_bytes = len(getattr(fallback_response, "body", b"") or b"")
            log_predict(502, "inference_error", response_bytes, runtime, latency_override=elapsed_ms)
            return fallback_response

    latency_ms = (time.perf_counter() - start) * 1000.0
    try:
        metrics.observe_predict_latency(getattr(runtime, "model_id", None), latency_ms)
    except Exception:
        pass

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

    try:
        enable_fallback = getattr(settings, "ENABLE_REGEX_FALLBACK", True)
    except Exception:
        enable_fallback = True

    if enable_fallback:
        try:
            fallback_tokens = detect_fallback(text)
            spans = merge_with_model_spans(spans, fallback_tokens, source_text=text)
        except Exception:
            pass

    spans_payload = [
        {"start_index": s.start_index, "end_index": s.end_index, "entity": s.entity}
        for s in spans
    ]
    response_bytes = len(json.dumps(spans_payload, ensure_ascii=False).encode("utf-8"))
    log_predict(200, None, response_bytes, runtime, latency_override=latency_ms)

    result = [schemas.Span(**span_dict) for span_dict in spans_payload]
    return result


@public_router.get("/health", response_model=schemas.HealthResponse, operation_id="health", tags=["Public"])
async def health_check(request: Request):
    """
    Health/readiness endpoint.

    Returns 200 with HealthResponse when active runtime is ready, otherwise raises a 503
    with standardized error envelope. Always includes process uptime in seconds.
    """
    settings = getattr(request.app.state, "settings", get_settings())
    # Compute monotonic uptime (best-effort)
    try:
        uptime = float(health.get_uptime_s())
    except Exception:
        uptime = 0.0

    # Inspect readiness using the runtime_manager
    try:
        readiness = health.readiness_check(runtime_manager)
        status = readiness.get("status", "degraded")
        model_id = readiness.get("model_id") or ""
        backend = readiness.get("backend") or settings.MODEL_BACKEND or ""
        runtime_ready = bool(readiness.get("runtime_ready", status == "ok"))
        detail = readiness.get("details")
    except Exception:
        try:
            _logger.exception("health readiness check failed")
        except Exception:
            pass
        status = "degraded"
        model_id = ""
        backend = settings.MODEL_BACKEND or ""
        runtime_ready = False
        detail = "runtime_check_failed"

    # Update process uptime metric (best-effort)
    try:
        metrics.set_process_uptime(uptime)
    except Exception:
        pass

    resp = schemas.HealthResponse(
        status=status,
        runtime_ready=runtime_ready,
        model_id=model_id,
        backend=backend,
        uptime_s=round(uptime, 3),
        details=detail,
    )

    payload = resp.model_dump()

    if status != "ok":
        # Use standardized error envelope for degraded state
        raise_http_error(503, "service_degraded", "active runtime is not available")

    return payload


@public_router.get("/health/liveness", operation_id="liveness", tags=["Public"])
async def liveness_check():
    """
    Lightweight liveness probe suitable for container HEALTHCHECK.

    - Verifies event loop responsiveness via a trivial await.
    - Optionally checks process RSS memory against HEALTH_MEMORY_THRESHOLD_MB (if configured).
    - Keeps imports local / optional (psutil is optional).
    """
    settings = get_settings()

    # Event loop responsiveness
    try:
        import asyncio
        await asyncio.sleep(0)
    except Exception:
        # event loop not responsive
        raise_http_error(503, "liveness_failed", "event loop not responsive")

    # Optional memory RSS check (best-effort; psutil optional)
    try:
        threshold_mb = getattr(settings, "HEALTH_MEMORY_THRESHOLD_MB", None)
        if threshold_mb:
            try:
                import psutil  # optional dependency; import locally
                rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
                if rss_mb > int(threshold_mb):
                    raise_http_error(503, "liveness_failed", "memory_threshold_exceeded")
            except ImportError:
                # psutil not installed -> skip memory check
                pass
            except Exception:
                # Any error when checking memory should result in degraded liveness.
                raise_http_error(503, "liveness_failed", "memory_check_error")
    except Exception:
        # Non-fatal: ensure liveness endpoint remains robust
        pass

    return {"alive": True}
