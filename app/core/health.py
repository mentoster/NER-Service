from __future__ import annotations

import time
from typing import Any, Dict, Optional, Callable, Tuple

# Record wallclock and monotonic start points on import.
START_TS: float = time.time()
START_MONO: float = time.monotonic()


def set_start_time(ts: float, mono: float) -> None:
    """
    Set start time markers for wallclock and monotonic reference.
    """
    global START_TS, START_MONO
    START_TS = float(ts)
    START_MONO = float(mono)


def get_uptime_s() -> float:
    """
    Return monotonic uptime in seconds since module import (process start) or since
    set_start_time was called. Uses time.monotonic() to avoid clock jumps.
    """
    # Ensure non-negative result even if START_MONO somehow is in the future.
    try:
        delta = time.monotonic() - START_MONO
        return float(delta) if delta >= 0.0 else 0.0
    except Exception:
        return 0.0


def check_readiness(runtime_manager_getter: Optional[Callable[[], Any]] = None) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Readiness helper returning a tuple (status, model_id, backend).
    Default getter uses app.model.runtime_manager.get_active_runtime().

    This small helper is intended for simple integrations that prefer a compact
    tuple response instead of the dict returned by `readiness_check`.
    """
    runtime = None
    try:
        if runtime_manager_getter is None:
            # local import to avoid heavy startup costs
            from app.model import runtime_manager as _rm  # type: ignore
            runtime = _rm.get_active_runtime()
        else:
            try:
                runtime = runtime_manager_getter()
            except Exception:
                runtime = None
    except Exception:
        runtime = None

    if runtime is None:
        return ("degraded", None, None)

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
        backend = getattr(runtime, "backend", None) or getattr(runtime, "name", None)
    except Exception:
        backend = None

    if not ready:
        return ("degraded", model_id, backend)

    return ("ok", model_id, backend)


# Keep existing dict-based readiness_check for backward compatibility and for use by other code.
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
            from app.model import runtime_manager as runtime_manager_module  # type: ignore
            runtime_manager = runtime_manager_module
    except Exception:
        runtime_manager = None  # type: ignore

    # Default degraded response
    out = {
        "status": "degraded",
        "model_id": None,
        "backend": None,
        "details": "no_active_runtime",
        "runtime_ready": False,
    }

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
        return {
            "status": "degraded",
            "model_id": None,
            "backend": None,
            "details": "runtime_check_failed",
            "runtime_ready": False,
        }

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
        return {
            "status": "degraded",
            "model_id": model_id,
            "backend": backend,
            "details": "runtime_not_ready",
            "runtime_ready": False,
        }

    return {
        "status": "ok",
        "model_id": model_id,
        "backend": backend,
        "details": None,
        "runtime_ready": True,
    }
