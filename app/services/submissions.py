from __future__ import annotations

import csv
import io
import json
import time
import asyncio
from typing import AsyncIterator, BinaryIO, Tuple, Optional, List

from app.api.errors import raise_http_error
from app.model.postprocess import token_labels_to_spans, TokenLabel as PostTokenLabel
from app.model.types import Label
from app.core.logging import get_logger
from app.core import metrics as metrics_core

_logger = get_logger(__name__)


def validate_csv_schema(headers: List[str]) -> Tuple[bool, str, str]:
    """
    Validate that headers contains 'id' and 'search_query' (case-insensitive).
    Returns (ok, error_message, example_csv).
    """
    normalized = [h.strip().lower() for h in headers if isinstance(h, str)]
    example = "id;search_query\n1;молоко 1л\n"
    if "id" in normalized and "search_query" in normalized:
        return True, "", example
    return False, "expected header with columns: id;search_query", example


async def stream_submission_csv(stream: BinaryIO, runtime_manager, settings) -> AsyncIterator[bytes]:
    """
    Async generator that reads an input CSV from `stream` and yields bytes of an output CSV.
    Input CSV expected columns: id;search_query (delimiter ; or ,).
    Output CSV columns: id;prediction;error

    Implementation notes:
      - Reads the input line-by-line using TextIOWrapper + asyncio.to_thread to avoid blocking event loop.
      - Preserves input order; processes rows sequentially.
      - Applies MAX_INPUT_LEN and per-row inference timeout.
      - Produces a CSV header first and yields each row as bytes.
    """
    max_len = int(getattr(settings, "MAX_INPUT_LEN", 4096))
    timeout_ms = int(getattr(settings, "PREDICT_TIMEOUT_MS", 5000))

    # Counters for the summary/log
    rows_processed = 0
    errors = 0
    start_time = time.perf_counter()

    # Wrap binary stream into text reader
    text_fh = io.TextIOWrapper(stream, encoding="utf-8", newline="")

    # Read header line (blocking in thread)
    try:
        first_line = await asyncio.to_thread(text_fh.readline)
    except Exception:
        _logger.exception("failed to read input CSV header")
        raise_http_error(400, "invalid_csv", "failed to read CSV header")

    if not first_line:
        raise_http_error(400, "invalid_csv", "empty CSV")

    # Detect delimiter (prefer ';' per spec)
    delimiter = ";" if ";" in first_line else ","
    try:
        reader = csv.reader([first_line], delimiter=delimiter)
        headers = [h.strip() for h in next(reader)]
    except Exception:
        raise_http_error(400, "invalid_csv", "failed to parse CSV header")

    ok, err_msg, example = validate_csv_schema(headers)
    if not ok:
        raise_http_error(400, "invalid_csv", f"{err_msg}; example:\n{example}")

    # Map header indices (case-insensitive)
    lower = [h.strip().lower() for h in headers]
    try:
        idx_id = lower.index("id")
        idx_q = lower.index("search_query")
    except ValueError:
        raise_http_error(400, "invalid_csv", f"missing required columns; example:\n{example}")

    # Fail fast if runtime is unavailable before starting the stream
    runtime = runtime_manager.get_active_runtime()
    if runtime is None or (hasattr(runtime, "ready") and not getattr(runtime, "ready", True)):
        raise_http_error(503, "runtime_unavailable", "model runtime is not available")

    # Emit output header
    out_header = ["id", "prediction", "error"]
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=";", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(out_header)
    yield buf.getvalue().encode("utf-8")
    buf.seek(0)
    buf.truncate(0)
    # Process input rows sequentially
    while True:
        try:
            line = await asyncio.to_thread(text_fh.readline)
        except Exception:
            _logger.exception("failed reading input CSV")
            break
        if not line:
            break
        if line.strip() == "":
            # skip blank lines
            continue

        # Parse a CSV row (simple, assumes rows do not contain newlines inside fields)
        try:
            row = next(csv.reader([line], delimiter=delimiter))
        except Exception:
            errors += 1
            writer.writerow(["", "", "invalid_row"])
            yield buf.getvalue().encode("utf-8")
            buf.seek(0)
            buf.truncate(0)
            continue

        # Extract fields safely
        row_id = row[idx_id].strip() if idx_id < len(row) else ""
        query = row[idx_q].strip() if idx_q < len(row) else ""

        rows_processed += 1

        # Enforce MAX_INPUT_LEN
        if len(query) > max_len:
            errors += 1
            writer.writerow([row_id, "", "input_too_long"])
            yield buf.getvalue().encode("utf-8")
            buf.seek(0)
            buf.truncate(0)
            continue

        # Resolve runtime snapshot
        runtime = runtime_manager.get_active_runtime()
        if runtime is None or (hasattr(runtime, "ready") and not getattr(runtime, "ready", True)):
            errors += 1
            writer.writerow([row_id, "", "runtime_unavailable"])
            yield buf.getvalue().encode("utf-8")
            buf.seek(0)
            buf.truncate(0)
            continue

        # Call runtime.predict with timeout (supports async or sync backends)
        pred_start = time.perf_counter()
        try:
            timeout_s = timeout_ms / 1000.0
            import inspect as _inspect

            pred_fn = getattr(runtime, "predict")
            if _inspect.iscoroutinefunction(pred_fn):
                tokens = await asyncio.wait_for(pred_fn(query, timeout_ms), timeout=timeout_s)
            else:
                tokens = await asyncio.wait_for(asyncio.to_thread(pred_fn, query, timeout_ms), timeout=timeout_s)
            try:
                elapsed_ms = (time.perf_counter() - pred_start) * 1000.0
                metrics_core.observe_predict_latency(getattr(runtime, "model_id", None), elapsed_ms)
            except Exception:
                pass
        except Exception as exc:
            from app.model.runtime import RuntimeNotReady, InferenceTimeout, InferenceError  # type: ignore

            elapsed_ms = (time.perf_counter() - pred_start) * 1000.0
            try:
                metrics_core.observe_predict_latency(getattr(runtime, "model_id", None), elapsed_ms)
            except Exception:
                pass

            errors += 1
            err_code = "inference_failed"
            if isinstance(exc, RuntimeNotReady):
                err_code = "runtime_not_ready"
            elif isinstance(exc, (InferenceTimeout, asyncio.TimeoutError, TimeoutError)):
                err_code = "predict_timeout"
            elif isinstance(exc, InferenceError):
                err_code = "inference_error"

            writer.writerow([row_id, "", err_code])
            yield buf.getvalue().encode("utf-8")
            buf.seek(0)
            buf.truncate(0)
            continue

        # Convert runtime token objects to postprocess.TokenLabel and spans
        post_tokens = []
        for t in tokens:
            lbl = getattr(t, "label", None)
            if isinstance(lbl, Label):
                label_str = lbl.value
            elif hasattr(lbl, "value"):
                label_str = str(getattr(lbl, "value"))
            elif isinstance(lbl, str):
                label_str = lbl
            else:
                label_str = "O" if lbl is None else str(lbl)
            post_tokens.append(
                PostTokenLabel(
                    text=getattr(t, "text", ""),
                    start=int(getattr(t, "start", 0)),
                    end=int(getattr(t, "end", 0)),
                    label=label_str,
                )
            )

        spans = token_labels_to_spans(post_tokens, source_text=query)
        spans_out = []
        for span in spans:
            entity = span.entity
            if isinstance(entity, Label):
                entity_val = entity.value
            else:
                entity_val = str(entity)
            spans_out.append({"start_index": span.start_index, "end_index": span.end_index, "entity": entity_val})
        try:
            pred_json = json.dumps(spans_out, ensure_ascii=False)
        except Exception:
            pred_json = json.dumps(spans_out)

        writer.writerow([row_id, pred_json, ""])
        yield buf.getvalue().encode("utf-8")
        buf.seek(0)
        buf.truncate(0)

    # Final metrics and summary log (best-effort; must not raise)
    duration_ms = (time.perf_counter() - start_time) * 1000.0
    try:
        # Prometheus-compatible labels are set via metrics_core in other places;
        # use inc_error as a generic increment hook for submission-related counters.
        metrics_core.inc_error("submission_requests")
        metrics_core.inc_error("submission_rows")
        if errors:
            metrics_core.inc_error("submission_errors")
    except Exception:
        pass

    try:
        _logger.info("submission_summary", extra={"rows_processed": rows_processed, "errors": errors, "duration_ms": round(duration_ms, 2)})
    except Exception:
        pass
