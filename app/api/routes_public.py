from __future__ import annotations

from typing import List, Optional
import time
import asyncio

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

_logger = get_logger(__name__)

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
    # Prefer settings injected on the FastAPI app instance (used in tests); fall back to global settings.
    settings = getattr(request.app.state, "settings", get_settings())
    # Use validated payload from Pydantic model
    text = payload.input or ""
    if not isinstance(text, str):
        raise_http_error(400, "invalid_request", "'input' must be a string")
    text = text.strip()

    # Empty input -> short-circuit
    if text == "":
        return []

    # Leave MAX_INPUT_LEN enforcement to validators; fallback best-effort
    max_len = getattr(settings, "MAX_INPUT_LEN", 4096)
    if len(text) > int(max_len):
        # Best-effort: still return 413 for very large inputs
        raise_http_error(413, "input_too_long", f"input length must be <= {max_len}")

    start = time.perf_counter()

    runtime = runtime_manager.get_active_runtime()
    # runtime may be None or have a readiness flag
    if runtime is None or (hasattr(runtime, "ready") and not getattr(runtime, "ready", True)):
        return error_response("runtime_unavailable", "model runtime is not available", 503)

    # Call runtime.predict (runtime implementations may be async or synchronous).
    # Avoid calling sync implementations directly on the event loop by offloading them.
    try:
        timeout_ms = int(getattr(settings, "PREDICT_TIMEOUT_MS", 5000))
        timeout_s = timeout_ms / 1000.0
        import inspect as _inspect

        pred_fn = getattr(runtime, "predict")
        if _inspect.iscoroutinefunction(pred_fn):
            result = await asyncio.wait_for(pred_fn(text, timeout_ms), timeout=timeout_s)
        else:
            # Offload synchronous predict to a thread to keep event loop responsive.
            result = await asyncio.wait_for(asyncio.to_thread(pred_fn, text, timeout_ms), timeout=timeout_s)

        if _inspect.isawaitable(result):
            tokens = await asyncio.wait_for(result, timeout=timeout_s)
        else:
            tokens = result
    except Exception as exc:
        # Ensure the mapping logic itself cannot raise and leak exceptions to ASGI middleware.
        try:
            # Log the caught exception for debugging mapping behavior (temporary)
            try:
                _logger.exception("predict handler caught exception", extra={"exc_type": type(exc).__name__, "exc": repr(exc)})
            except Exception:
                pass

            # Map runtime exceptions to consistent error envelopes and increment metrics
            from app.model.runtime import RuntimeNotReady, InferenceTimeout, InferenceError

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            try:
                metrics.observe_predict_latency(getattr(runtime, "model_id", None), elapsed_ms)
            except Exception:
                pass

            # best-effort increment error metric (do not crash on metrics failures)
            try:
                from app.core.metrics import inc_error as _inc_error
            except Exception:
                _inc_error = None

            if isinstance(exc, RuntimeNotReady):
                if _inc_error:
                    try:
                        _inc_error("runtime_not_ready")
                    except Exception:
                        pass
                return error_response("runtime_not_ready", "model runtime not ready", 503)

            # Map coroutine/outer timeouts to predict timeout semantics as well.
            import concurrent.futures as _concfut  # local import for compatibility checks
            timeout_types = (
                InferenceTimeout,
                asyncio.TimeoutError,
                asyncio.CancelledError,
                TimeoutError,
                getattr(_concfut, "TimeoutError", TimeoutError),
            )
            if isinstance(exc, timeout_types):
                if _inc_error:
                    try:
                        _inc_error("predict_timeout")
                    except Exception:
                        pass
                # Use 504 Gateway Timeout semantics for prediction timeouts
                return error_response("predict_timeout", "inference timed out", 504)

            if isinstance(exc, InferenceError):
                if _inc_error:
                    try:
                        _inc_error("inference_error")
                    except Exception:
                        pass
                # Treat runtime errors as bad gateway
                return error_response("inference_error", "inference failed", 502)

            # Fallback generic mapping
            if _inc_error:
                try:
                    _inc_error("inference_error")
                except Exception:
                    pass
            return error_response("inference_error", "inference failed", 502)
        except Exception:
            # Defensive fallback: if anything goes wrong while handling the original exception,
            # log and return a sanitized 502 response so the middleware does not convert to 500.
            try:
                _logger.exception("predict handler mapping failed", extra={"orig_exc_type": type(exc).__name__})
            except Exception:
                pass
            return error_response("inference_error", "inference failed", 502)

    # Record prediction latency
    latency_ms = (time.perf_counter() - start) * 1000.0
    try:
        metrics.observe_predict_latency(getattr(runtime, "model_id", None), latency_ms)
    except Exception:
        # metrics must not impact response
        pass

    # Convert runtime TokenLabel -> postprocess.TokenLabel (string label)
    post_tokens: List[PostTokenLabel] = []
    # runtime token may be dataclass TokenLabel from app.model.types
    for t in tokens:
        # label may be enum or string
        lbl = getattr(t, "label", None)
        if hasattr(lbl, "value"):
            label_str = lbl.value
        else:
            label_str = str(lbl)
        post_tokens.append(PostTokenLabel(text=getattr(t, "text", ""), start=int(getattr(t, "start", 0)), end=int(getattr(t, "end", 0)), label=label_str))

    # Convert token labels to spans
    spans = token_labels_to_spans(post_tokens, source_text=text)

    # Optional regex fallback merge
    try:
        enable_fallback = getattr(settings, "ENABLE_REGEX_FALLBACK", True)
    except Exception:
        enable_fallback = True

    if enable_fallback:
        try:
            fallback_tokens = detect_fallback(text)
            spans = merge_with_model_spans(spans, fallback_tokens, source_text=text)
        except Exception:
            # best-effort: fallback errors must not break main flow
            pass

    # Serialize to Pydantic schema objects (will be JSON-serializable)
    result = [schemas.Span(start_index=s.start_index, end_index=s.end_index, entity=s.entity) for s in spans]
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
