from __future__ import annotations

from typing import List, Optional
import time

from fastapi import APIRouter, Request

from app.api import schemas
from app.api.errors import raise_http_error
from app.core.settings import get_settings
from app.core import metrics
from app.core import health
from app.model import runtime_manager
from app.model.runtime_manager import get_active_runtime
from app.model.postprocess import token_labels_to_spans, TokenLabel as PostTokenLabel
from app.model.regex_fallback import detect_fallback, merge_with_model_spans

# Public router exported for inclusion in app factory
public_router = APIRouter()


@public_router.post("/api/predict", response_model=List[schemas.Span], operation_id="predict", tags=["Public"])
async def predict(payload: schemas.PredictRequest):
    """
    Public prediction endpoint.

    Example request:
      {"input": "молоко 1л"}
    Example response:
      [{"start_index": 0, "end_index": 6, "entity": "TYPE"}]

    Behavior:
      - Accepts JSON body with {"input": "<text>"} (trimmed).
      - Empty / whitespace-only -> return [] with 200.
      - Enforces MAX_INPUT_LEN via model validators.
      - Uses active runtime to run inference; returns 503 if no runtime or not ready.
      - Postprocesses token labels -> spans and optionally applies regex fallback.
      - Observes predict latency metric.
    """
    settings = get_settings()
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

    # Retrieve request id and start timer
    request_id: Optional[str] = getattr(request.state, "request_id", None)
    start = time.perf_counter()

    runtime = get_active_runtime()
    # runtime may be None or have a readiness flag
    if runtime is None or (hasattr(runtime, "ready") and not getattr(runtime, "ready", True)):
        raise_http_error(503, "runtime_unavailable", "model runtime is not available")

    # Call runtime.predict (runtime implementations raise typed exceptions)
    try:
        tokens = await runtime.predict(text, timeout_ms=int(getattr(settings, "PREDICT_TIMEOUT_MS", 5000)))
    except Exception as exc:
        # Map runtime exceptions to consistent error envelopes
        from app.model.runtime import RuntimeNotReady, InferenceTimeout, InferenceError

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        try:
            metrics.observe_predict_latency(getattr(runtime, "model_id", None), elapsed_ms)
        except Exception:
            pass

        if isinstance(exc, RuntimeNotReady):
            raise_http_error(503, "runtime_not_ready", "model runtime not ready")
        if isinstance(exc, InferenceTimeout):
            raise_http_error(503, "inference_timeout", "inference timed out")
        # generic inference error
        raise_http_error(503, "inference_error", "inference failed")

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
    settings = get_settings()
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
    except Exception:
        status = "degraded"
        model_id = ""
        backend = settings.MODEL_BACKEND or ""

    # Update process uptime metric (best-effort)
    try:
        metrics.set_process_uptime(uptime)
    except Exception:
        pass

    resp = schemas.HealthResponse(status=status, model_id=model_id, backend=backend, uptime_s=round(uptime, 3))

    if status != "ok":
        # Use standardized error envelope for degraded state
        raise_http_error(503, "service_degraded", "active runtime is not available")

    return resp
