# app/core/log_reader.py
from __future__ import annotations

import gzip
import glob
import json
import os
import re
from typing import Iterable, List, Optional

# metrics helper (best-effort import)
try:
    from app.core.metrics import inc_error  # type: ignore
except Exception:
    import logging

    logging.debug("metrics module not available; error counting disabled")

    def inc_error(err_type: str) -> None:  # type: ignore
        return


_SENSITIVE_KEY_RE = re.compile(r"(?i)(?:secret|token|password|passwd)")


def _redact_obj(obj):
    """
    Redact sensitive keys from a JSON-parsed object in-place (returns new object).
    - Keys matching regex for secret/token/password are replaced with "[REDACTED]".
    - Removes exception/stack-trace fields named "exc" to avoid exposing internal traces.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if _SENSITIVE_KEY_RE.search(k):
                out[k] = "[REDACTED]"
                continue
            if k == "exc":
                # Do not expose stack traces
                out[k] = "[REDACTED]"
                continue
            out[k] = _redact_obj(v)
        return out
    if isinstance(obj, list):
        return [_redact_obj(v) for v in obj]
    # primitives -> return as-is
    return obj


def _iter_lines_reverse_text(path: str, chunk_size: int = 8192) -> Iterable[str]:
    """
    Yield lines from a text file in reverse order (newest first) without loading whole file.
    Binary-safe and decodes using utf-8 with replacement for invalid bytes.
    """
    with open(path, "rb") as fh:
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
            # keep the first piece as it may be incomplete
            buffer = lines[0]
            # yield complete lines in reverse order
            for part in reversed(lines[1:]):
                yield part.decode("utf-8", errors="replace")
        # yield remaining partial line (start of file)
        if buffer:
            yield buffer.decode("utf-8", errors="replace")


def _iter_lines_reverse_gzip(path: str) -> Iterable[str]:
    """
    For gzip rotated files, we read sequentially and yield reversed lines.
    Rotated gzip files are typically small enough to read fully.
    """
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except Exception:
        # If decompress fails, treat as empty
        lines = []
    for line in reversed([line.rstrip("\n") for line in lines]):
        yield line


def tail_json_logs(
    log_dir: str,
    filename_pattern: str,
    limit: int = 100,
    level: Optional[str] = None,
) -> List[dict]:
    """
    Tail JSONL log files in `log_dir` matching `filename_pattern` (e.g. "app.log").
    - Reads current file and rotated files (e.g., app.log.1, app.log.2.gz) from newest to oldest.
    - Supports plain text and .gz rotated files.
    - Parses each line as JSON; skips malformed lines and increments errors_total{type="log_read"} via metrics.inc_error.
    - Applies optional `level` filter case-insensitively.
    - Redacts keys matching secret/token/password patterns and fields named "exc".
    - Returns list of parsed JSON objects in descending time order (newest first).
    """
    if limit <= 0:
        return []

    level_lc = level.lower() if level else None

    # Build glob: include base filename and any rotated variants (e.g., app.log*)
    pattern = os.path.join(log_dir, filename_pattern + "*")
    candidates = []
    for candidate in glob.glob(pattern):
        try:
            mtime = os.path.getmtime(candidate)
        except OSError:
            continue
        candidates.append((candidate, mtime))
    candidates = [path for path, _ in sorted(candidates, key=lambda item: item[1], reverse=True)]

    results: List[dict] = []
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            if path.endswith(".gz"):
                line_iter = _iter_lines_reverse_gzip(path)
            else:
                line_iter = _iter_lines_reverse_text(path)
        except Exception:
            # If opening fails, count error and continue
            try:
                inc_error("log_read")
            except Exception:
                pass
            continue

        for raw in line_iter:
            if not raw:
                continue
            # Some rotated files may contain partial trailing chunk with no newline; handle gracefully
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                # malformed JSON line -> increment metric and skip
                try:
                    inc_error("log_read")
                except Exception:
                    pass
                continue
            if not isinstance(obj, dict):
                # Expect an object per line; otherwise skip
                continue
            # optional level filter
            if level_lc:
                entry_level = str(obj.get("level", "")).lower()
                if entry_level != level_lc:
                    continue
            # redact sensitive fields
            try:
                obj = _redact_obj(obj)
            except Exception:
                # If redaction fails, avoid exposing raw object — redact whole entry
                obj = {"msg": "[REDACTED]"}
            results.append(obj)
            if len(results) >= limit:
                return results
    return results
