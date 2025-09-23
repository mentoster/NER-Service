from __future__ import annotations

import asyncio
import inspect
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from app.core.logging import get_logger
from app.core.metrics import set_active_model, inc_error
from app.core.settings import get_settings
from app.model.runtime import (
    BaseRuntime,
    FakeRuntime,
    HFRuntimeStub,
    OnnxRuntimeStub,
    InferenceError,
    InferenceTimeout,
    RuntimeNotReady,
)
from app.model.types import Label

_logger = get_logger(__name__)

_lock = threading.RLock()
_active_runtime: Optional[BaseRuntime] = None
_active_model_id: Optional[str] = None
_active_backend: Optional[str] = None

# per-model activation state
# model_id -> { state: "idle"|"warming"|"ready"|"failed", errors: List[str], activated_at: Optional[iso], task: Optional[asyncio.Task] }
_states: Dict[str, Dict[str, Any]] = {}


# Allow tests to override runtime creation behavior by monkeypatching this.
def _sanitize_labels(labels: Sequence[str]) -> List[str]:
    if not labels:
        return list(Label.bio_values())
    sanitized: List[str] = []
    for raw in labels:
        try:
            sanitized.append(Label.from_value(raw).value)
        except Exception:
            # Unknown labels are ignored; downstream runtime will validate
            try:
                _logger.debug("dropping unknown label", extra={"label": str(raw)})
            except Exception:
                pass
            continue
    return sanitized or list(Label.bio_values())


def _default_runtime_factory(backend: str, version_dir: str, labels: Sequence[str]) -> BaseRuntime:
    """Construct a runtime for the requested backend, preferring real implementations."""

    b = (backend or "").lower()
    label_values = _sanitize_labels(labels)

    if b == "onnx":
        try:
            from app.model.onnx_runtime import OnnxRuntime  # import lazily

            return OnnxRuntime(model_dir=version_dir, labels=label_values)
        except Exception as exc:  # pragma: no cover - defensive fallback
            _logger.warning(
                "onnx runtime import failed; using stub",
                extra={"backend": backend, "version_dir": version_dir, "error": str(exc)},
            )
            return OnnxRuntimeStub()

    if b == "hf":
        try:
            from app.model.hf_runtime import HFRuntime  # import lazily

            model_id = os.path.basename(os.path.normpath(version_dir)) or None
            return HFRuntime(model_dir=version_dir, model_id=model_id)
        except Exception as exc:  # pragma: no cover - defensive fallback
            _logger.warning(
                "hf runtime import failed; using stub",
                extra={"backend": backend, "version_dir": version_dir, "error": str(exc)},
            )
            return HFRuntimeStub()

    # for tests convenience allow "fake" backend or unknown -> FakeRuntime
    fake_labels = label_values or [lbl.value for lbl in Label]
    return FakeRuntime(name=f"fake-{uuid.uuid4().hex[:6]}", labels=fake_labels, model_id=None, backend=backend)


_runtime_factory = _default_runtime_factory


def set_runtime_factory(fn) -> None:
    """
    (Testing helper) Override how runtime instances are constructed.
    """
    global _runtime_factory
    _runtime_factory = fn


def get_active_runtime() -> Optional[BaseRuntime]:
    """
    Return a snapshot reference to the currently active runtime (or None).
    Callers may hold onto the returned object for the duration of a prediction call.
    """
    with _lock:
        return _active_runtime


def current_runtime_info() -> Optional[dict]:
    """
    Convenience accessor returning a small dict describing the current runtime or None.

    Returned dict example:
      {"model_id": "m1", "backend": "onnx", "state": {"state": "ready", ...}}

    This accessor is intentionally minimal and non-blocking to keep health checks
    fast and free of heavy introspection.
    """
    with _lock:
        if _active_runtime is None:
            return None
        model_id = _active_model_id
        backend = _active_backend
        # Provide per-model status if available (best-effort).
        try:
            status = get_model_status(model_id) if model_id else None
        except Exception:
            status = None
        return {"model_id": model_id, "backend": backend, "state": status}


def _set_state(model_id: str, **kwargs) -> None:
    with _lock:
        s = _states.setdefault(model_id, {"state": "idle", "errors": [], "activated_at": None, "task": None})
        s.update(kwargs)


def get_model_status(model_id: str) -> Dict[str, Any]:
    with _lock:
        s = _states.get(model_id)
        if not s:
            return {"state": "idle", "errors": [], "activated_at": None}
        return {"state": s.get("state"), "errors": list(s.get("errors", [])), "activated_at": s.get("activated_at")}


async def _run_warmup_and_activate(model_id: str, version_dir: str, backend: str, labels: Sequence[str]) -> None:
    """
    Background coroutine that constructs runtime, warms it up and on success swaps atomically.
    """
    settings = get_settings()
    warmup_queries = int(getattr(settings, "WARMUP_QUERIES", 3))
    timeout_ms = int(getattr(settings, "PREDICT_TIMEOUT_MS", 5000))
    base_storage = settings.MODEL_STORAGE_PATH

    errors: List[str] = []

    try:
        # create runtime instance (may be sync or async-friendly)
        try:
            new_runtime = _runtime_factory(backend, version_dir, labels)
            # attach metadata if available
            if hasattr(new_runtime, "model_id"):
                try:
                    new_runtime.model_id = model_id
                except Exception:
                    pass
            if hasattr(new_runtime, "backend"):
                try:
                    new_runtime.backend = backend
                except Exception:
                    pass
        except Exception as exc:
            errors.append(f"failed to construct runtime: {exc}")
            _logger.exception("runtime construction failed", extra={"model_id": model_id})
            raise

        # Allow runtimes to perform explicit load/init before warmup when supported.
        load_session = getattr(new_runtime, "load_session", None)
        if callable(load_session):
            try:
                load_result = load_session()
                if asyncio.iscoroutine(load_result):
                    await load_result
            except Exception as exc:
                msg = f"runtime load_session failed: {exc}"
                errors.append(msg)
                _logger.exception(msg, extra={"model_id": model_id})
                _set_state(model_id, state="failed", errors=errors, task=None)
                try:
                    inc_error("activation_load_failed")
                except Exception:
                    pass
                return

        # Warmup loop
        # Use a short canonical sample to warm model
        sample = "warmup"
        predict_fn = getattr(new_runtime, "predict", None)
        for i in range(warmup_queries):
            try:
                if predict_fn is None:
                    raise InferenceError("runtime missing predict()")

                if inspect.iscoroutinefunction(predict_fn):
                    await predict_fn(sample, timeout_ms)
                else:
                    result = await asyncio.to_thread(predict_fn, sample, timeout_ms)
                    if inspect.isawaitable(result):
                        # Fallback: await coroutine objects returned from sync call
                        await asyncio.wait_for(result, timeout=timeout_ms / 1000.0)
            except InferenceTimeout:
                msg = f"warmup timeout on attempt {i+1}"
                errors.append(msg)
                _logger.warning(msg, extra={"model_id": model_id})
                break
            except RuntimeNotReady:
                msg = f"runtime not ready during warmup attempt {i+1}"
                errors.append(msg)
                _logger.warning(msg, extra={"model_id": model_id})
                break
            except InferenceError:
                msg = f"runtime error during warmup attempt {i+1}"
                errors.append(msg)
                _logger.exception(msg, extra={"model_id": model_id})
                break
            except Exception as exc:
                msg = f"unexpected warmup error on attempt {i+1}: {exc}"
                errors.append(msg)
                _logger.exception(msg, extra={"model_id": model_id})
                break

        if errors:
            # mark failed
            _set_state(model_id, state="failed", errors=errors, task=None)
            try:
                inc_error("activation_failed")
            except Exception:
                pass
            return

        # All warmups succeeded -> swap atomically
        activated_at = datetime.now(timezone.utc).isoformat()
        current_link = os.path.join(base_storage, model_id, "current")
        tmp_name = f".tmp.current.{uuid.uuid4().hex}"
        tmp_link = os.path.join(os.path.dirname(current_link), tmp_name)
        try:
            # Create parent directory for symlink if needed
            os.makedirs(os.path.dirname(current_link), exist_ok=True)
            # Create tmp symlink pointing at version_dir
            try:
                if os.path.exists(tmp_link):
                    os.unlink(tmp_link)
                os.symlink(version_dir, tmp_link)
            except OSError:
                # if symlink creation fails (e.g., on some filesystems), create a small temp file with path content and then os.replace
                with open(tmp_link, "w", encoding="utf-8") as fh:
                    fh.write(str(version_dir))
            # Atomic replace
            os.replace(tmp_link, current_link)
        except Exception as exc:
            _logger.exception("failed to update current symlink", extra={"model_id": model_id, "version_dir": version_dir})
            errors.append(f"failed to update current symlink: {exc}")
            _set_state(model_id, state="failed", errors=errors, task=None)
            try:
                inc_error("activation_symlink_failed")
            except Exception:
                pass
            return

        # perform pointer swap
        with _lock:
            global _active_runtime, _active_model_id, _active_backend
            _active_runtime = new_runtime
            _active_model_id = model_id
            _active_backend = backend

        # update metrics
        try:
            set_active_model(model_id, backend, getattr(new_runtime, "max_seq_len", ""))
        except Exception:
            pass

        _set_state(model_id, state="ready", errors=[], activated_at=activated_at, task=None)
        _logger.info("model activated", extra={"model_id": model_id, "version_dir": version_dir, "backend": backend})
        # Let old runtime be garbage-collected when no references remain.
    except Exception as exc:
        # If unexpected exception bubbled up
        _logger.exception("activation task failed unexpectedly", extra={"model_id": model_id})
        errors.append(str(exc))
        _set_state(model_id, state="failed", errors=errors, task=None)
        try:
            inc_error("activation_exception")
        except Exception:
            pass


def activate_model(model_id: str, version_dir: str, backend: str, labels: Sequence[str]) -> Dict[str, Any]:
    """
    Begin background activation of a model version.

    Returns immediately with accepted status. The background task performs warmup
    and swaps the active runtime on success.

    Idempotent when a model is already warming: returns current warming state.
    """
    with _lock:
        s = _states.get(model_id)
        if s and s.get("state") == "warming":
            return {"accepted": True, "state": "warming"}
        # set warming state and spawn task
        _set_state(model_id, state="warming", errors=[], activated_at=None, task=None)
        loop = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        coro = _run_warmup_and_activate(model_id, version_dir, backend, labels)
        if loop and loop.is_running():
            task = loop.create_task(coro)
        else:
            # Start background loop in a new thread if no running loop in this thread.
            def _start_loop_and_task(coro_inner):
                try:
                    new_loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(new_loop)
                    task = new_loop.create_task(coro_inner)
                    _set_state(model_id, task=task)
                    new_loop.run_until_complete(task)
                except Exception:
                    _logger.exception("background activation thread failed", extra={"model_id": model_id})

            t = threading.Thread(target=_start_loop_and_task, args=(coro,), daemon=True)
            t.start()
            task = None  # background thread stores task in state when started
        _set_state(model_id, task=task)
        return {"accepted": True, "state": "warming"}


async def wait_for_activation(model_id: str, timeout: Optional[float] = 10.0) -> Dict[str, Any]:
    """
    Await until the activation finishes (ready|failed) or timeout (seconds) elapses.
    Returns final get_model_status(model_id).
    """
    deadline = time.time() + (timeout or 0)
    while True:
        st = get_model_status(model_id)
        if st.get("state") not in ("warming", "idle"):
            return st
        # check task object if any and await it
        with _lock:
            task = _states.get(model_id, {}).get("task")
        if isinstance(task, asyncio.Task):
            try:
                cur_loop = asyncio.get_running_loop()
                task_loop = getattr(task, "get_loop", None)
                if callable(task_loop) and task_loop() is not cur_loop:
                    if timeout is not None and time.time() > deadline:
                        return get_model_status(model_id)
                    await asyncio.sleep(0.05)
                    continue

                remaining = max(0.0, deadline - time.time())
                await asyncio.wait_for(task, timeout=remaining)
            except asyncio.TimeoutError:
                return get_model_status(model_id)
            except Exception:
                # loop and re-check state
                await asyncio.sleep(0.05)
                continue
        else:
            # no asyncio.Task available: poll
            if timeout is not None and time.time() > deadline:
                return get_model_status(model_id)
            await asyncio.sleep(0.05)


__all__ = [
    "get_active_runtime",
    "activate_model",
    "get_model_status",
    "wait_for_activation",
    "set_runtime_factory",
    "current_runtime_info",
]
