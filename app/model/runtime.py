from __future__ import annotations

import abc
import asyncio
import atexit
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Sequence

from app.model.types import Label, TokenLabel


class RuntimeNotReady(Exception):
    """Raised when a runtime is not yet ready to accept inference requests."""
    pass


class InferenceTimeout(Exception):
    """Raised when an inference request exceeds the given timeout."""
    pass


class InferenceError(Exception):
    """Raised for non-timeout runtime errors during inference."""
    pass


# Threadpool helper for offloading synchronous, CPU-bound predict implementations.
# The pool is created lazily based on app settings to avoid heavy startup costs.
_threadpool: ThreadPoolExecutor | None = None
_threadpool_lock = threading.Lock()


def _get_threadpool() -> ThreadPoolExecutor | None:
    """
    Lazily construct a ThreadPoolExecutor when PREDICT_THREADPOOL_WORKERS is configured.
    Return None to indicate usage of asyncio.to_thread (default) when unset.
    """
    global _threadpool
    if _threadpool is not None:
        return _threadpool
    try:
        # Import settings lazily to avoid import-time cycles
        from app.core.settings import get_settings

        settings = get_settings()
        workers = getattr(settings, "PREDICT_THREADPOOL_WORKERS", None)
        if workers:
            with _threadpool_lock:
                if _threadpool is None:
                    _threadpool = ThreadPoolExecutor(
                        max_workers=int(workers),
                        thread_name_prefix="predict",
                    )
                    atexit.register(_threadpool.shutdown, wait=False, cancel_futures=True)
            return _threadpool
    except Exception:
        # Best-effort: fall back to None and use asyncio.to_thread
        return None
    return None


async def run_in_executor(func, /, *args, **kwargs):
    """
    Async helper that runs a synchronous callable in a configured threadpool (if set)
    or via asyncio.to_thread otherwise. Returns the function result.
    """
    executor = _get_threadpool()
    if executor is None:
        # Prefer asyncio.to_thread when no explicit executor configured.
        return await asyncio.to_thread(func, *args, **kwargs)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, lambda: func(*args, **kwargs))


class BaseRuntime(abc.ABC):
    """Abstract runtime contract.

    Implementations must be async-friendly and raise the exceptions defined above:
      - RuntimeNotReady if the runtime cannot serve requests
      - InferenceTimeout if a call exceeds the provided timeout
      - InferenceError for other runtime failures
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        ...

    @property
    @abc.abstractmethod
    def labels(self) -> Sequence[str]:
        ...

    @property
    @abc.abstractmethod
    def max_seq_len(self) -> int:
        ...

    @abc.abstractmethod
    async def predict(self, text: str, timeout_ms: int) -> List[TokenLabel]:
        """Run inference on text within timeout_ms milliseconds.

        Implementations must obey the timeout and raise InferenceTimeout when exceeded.
        """


class FakeRuntime(BaseRuntime):
    """Lightweight fake runtime for tests.

    Parameters:
        name: runtime name used for identification.
        labels: optional list of label names (str or Label); defaults to all Label values.
        max_seq_len: maximum sequence length advertised by the runtime.
        ready: whether the runtime is ready to serve.
        latency_ms: artificial latency to simulate inference time.
        tokens: optional list of TokenLabel to return; if None a single O token spanning the text is returned.
        raise_on_predict: optional exception instance to raise during predict (wrapped as InferenceError).
    """

    def __init__(
        self,
        name: str = "fake",
        labels: Optional[Sequence[str]] = None,
        max_seq_len: int = 512,
        ready: bool = True,
        latency_ms: int = 0,
        tokens: Optional[List[TokenLabel]] = None,
        raise_on_predict: Optional[Exception] = None,
        model_id: Optional[str] = None,
        backend: Optional[str] = None,
    ) -> None:
        self._name = name
        if labels is None:
            self._labels = [lbl.value for lbl in Label]
        else:
            # allow Label enum members or raw strings
            self._labels = [lbl.value if isinstance(lbl, Label) else str(lbl) for lbl in labels]
        self._max_seq_len = max_seq_len
        self.ready = ready
        self._latency_ms = max(0, int(latency_ms))
        self._tokens = tokens
        self._raise_on_predict = raise_on_predict
        self.model_id = model_id
        self.backend = backend

    @property
    def name(self) -> str:
        return self._name

    @property
    def labels(self) -> Sequence[str]:
        return list(self._labels)

    @property
    def max_seq_len(self) -> int:
        return int(self._max_seq_len)

    async def predict(self, text: str, timeout_ms: int) -> List[TokenLabel]:
        if not self.ready:
            raise RuntimeNotReady("Runtime is not ready")

        # Simulate latency and respect timeout_ms
        try:
            await asyncio.wait_for(asyncio.sleep(self._latency_ms / 1000.0), timeout=timeout_ms / 1000.0)
        except asyncio.TimeoutError as e:
            raise InferenceTimeout(f"Inference exceeded timeout of {timeout_ms}ms") from e

        if self._raise_on_predict:
            try:
                raise self._raise_on_predict
            except Exception as e:
                # Wrap implementation errors to InferenceError to match contract
                raise InferenceError("Runtime error during inference") from e

        if self._tokens is not None:
            # return shallow copy to avoid tests mutating internal state
            return list(self._tokens)

        # Default behavior: emit a single O token covering entire text
        return [TokenLabel(text=text, start=0, end=len(text), label=Label.O)]


class HFRuntimeStub(BaseRuntime):
    """Placeholder for a HuggingFace runtime implementation."""

    @property
    def name(self) -> str:
        return "hf_stub"

    @property
    def labels(self) -> Sequence[str]:
        raise NotImplementedError("HF runtime stub is not implemented")

    @property
    def max_seq_len(self) -> int:
        raise NotImplementedError("HF runtime stub is not implemented")

    async def predict(self, text: str, timeout_ms: int) -> List[TokenLabel]:
        raise NotImplementedError("HF runtime stub is not implemented")


class OnnxRuntimeStub(BaseRuntime):
    """Placeholder for an ONNX runtime implementation."""

    @property
    def name(self) -> str:
        return "onnx_stub"

    @property
    def labels(self) -> Sequence[str]:
        raise NotImplementedError("ONNX runtime stub is not implemented")

    @property
    def max_seq_len(self) -> int:
        raise NotImplementedError("ONNX runtime stub is not implemented")

    async def predict(self, text: str, timeout_ms: int) -> List[TokenLabel]:
        raise NotImplementedError("ONNX runtime stub is not implemented")


__all__ = [
    "BaseRuntime",
    "FakeRuntime",
    "HFRuntimeStub",
    "InferenceError",
    "InferenceTimeout",
    "OnnxRuntimeStub",
    "RuntimeNotReady",
]
