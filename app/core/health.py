from __future__ import annotations

import time
from typing import Any, Dict, Optional

# Record wallclock and monotonic start points on import.
START_TS: float = time.time()
START_MONO: float = time.monotonic()


def get_uptime_s() -> float:
    """
    Return monotonic uptime in seconds since module import (process start).
    Uses time.monotonic() to avoid clock jumps.
    """
    return time.monotonic() - START_MONO


def readiness_check(runtime_manager: Optional[Any] = None) -> Dict[str, Optional[str]]:
    """
    Inspect the provided runtime_manager (or import the default) and return a
    simple readiness dict:

    {
        "status": "ok" | "degraded",
        "model_id": Optional[str],
        "backend": Optional[str],
        "details": Optional[str]  # short machine-readable detail or None
    }

    This helper avoids heavy imports and does only minimal, defensive attribute
    reads from the runtime object.
    """
    try:
        if runtime_manager is None:
            # local import to keep module import cheap
            from app.model import runtime_manager as runtime_manager  # type: ignore
    except Exception:
        runtime_manager = None  # type: ignore

    # Default degraded response
    out = {"status": "degraded", "model_id": None, "backend": None, "details": "no_active_runtime"}

    try:
        if runtime_manager is None:
            return out

        # runtime_manager provides get_active_runtime()
        get_active = getattr(runtime_manager, "get_active_runtime", None)
        if get_active is None:
            return out

        runtime = get_active()
    except Exception:
        # Any error consulting runtime_manager -> degraded with sanitized detail
        return {"status": "degraded", "model_id": None, "backend": None, "details": "runtime_check_failed"}

    if runtime is None:
        return out

    # Determine readiness: some runtimes expose 'ready' attribute
    try:
        ready = getattr(runtime, "ready", True)
    except Exception:
        ready = False

    model_id = None
    backend = None
    try:
        model_id = getattr(runtime, "model_id", None)
    except Exception:
        model_id = None
    try:
        # prefer explicit 'backend' attr, fall back to 'name'
        backend = getattr(runtime, "backend", None) or getattr(runtime, "name", None)
    except Exception:
        backend = None

    if not ready:
        return {"status": "degraded", "model_id": model_id, "backend": backend, "details": "runtime_not_ready"}

    return {"status": "ok", "model_id": model_id, "backend": backend, "details": None}
