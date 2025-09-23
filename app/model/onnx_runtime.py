"""app/model/onnx_runtime.py
Minimal ONNX Runtime (MVP) implementation.

Integration notes and usage:
- Bundle layout: model_dir/onnx/*.onnx, labels.json, manifest.json
- Example:
    runtime = OnnxRuntime(
        model_dir="models/myid/sha",
        labels=[
            "B-TYPE",
            "I-TYPE",
            "B-BRAND",
            "I-BRAND",
            "B-VOLUME",
            "I-VOLUME",
            "B-PERCENT",
            "I-PERCENT",
            "O",
        ],
    )
    await runtime.load_session()
    tokens = await runtime.predict("спрей 1 л", timeout_ms=5000)

This module avoids importing onnxruntime at module import time to keep the
import lightweight for test environments. Heavy onnxruntime imports occur in
load_session so tests may inject a fake "onnxruntime" into sys.modules.
"""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.model.runtime import BaseRuntime, RuntimeNotReady, InferenceTimeout, InferenceError
from app.model.types import TokenLabel, Label
from app.core.settings import get_settings


class OnnxRuntime(BaseRuntime):
    """Async-compatible wrapper around onnxruntime.InferenceSession (MVP).

    Notes:
    - Heavy dependency on `onnxruntime` is imported lazily inside load_session.
    - predict() runs synchronous session.run inside a thread via asyncio.to_thread
      and enforces timeout with asyncio.wait_for.
    """

    name = "onnx"

    def __init__(self, model_dir: str, labels: List[str], session_options: Optional[dict] = None) -> None:
        self._model_dir = model_dir
        self._labels = list(labels)
        self._session_options_cfg = dict(session_options) if session_options else {}
        self._session = None
        self.ready = False
        self._max_seq_len = None  # try to read from manifest
        self._last_input_text: Optional[str] = None

    @property
    def labels(self) -> Sequence[str]:
        return list(self._labels)

    @property
    def max_seq_len(self) -> int:
        if self._max_seq_len is not None:
            return int(self._max_seq_len)
        # fallback to settings.MAX_INPUT_LEN
        settings = get_settings()
        return int(getattr(settings, "MAX_INPUT_LEN", 4096))

    def _manifest_path(self) -> str:
        return os.path.join(self._model_dir, "manifest.json")

    async def load_session(self) -> None:
        """Create onnxruntime.SessionOptions and InferenceSession."""
        try:
            # import lazily to allow tests to inject fake module
            import onnxruntime  # type: ignore
        except Exception as exc:
            raise InferenceError("ONNX runtime not available; install onnxruntime") from exc

        # Try to read manifest for max_seq_len (optional)
        try:
            if os.path.exists(self._manifest_path()):
                with open(self._manifest_path(), "r", encoding="utf-8") as f:
                    m = json.load(f)
                    if isinstance(m, dict) and "seq_len" in m:
                        self._max_seq_len = int(m.get("seq_len"))
        except Exception:
            # ignore manifest parsing errors for MVP
            self._max_seq_len = None

        # Build SessionOptions
        try:
            so = onnxruntime.SessionOptions()
            # Accept tuning from settings when present (flexible keys)
            settings = get_settings()
            intra = getattr(settings, "ONNX_INTRA_OP_THREADS", None)
            inter = getattr(settings, "ONNX_INTER_OP_THREADS", None)
            if intra is None:
                intra = getattr(settings, "INTRA_OP_THREADS", None)
            if inter is None:
                inter = getattr(settings, "INTER_OP_THREADS", None)
            if intra:
                try:
                    so.intra_op_num_threads = int(intra)
                except Exception:
                    pass
            if inter:
                try:
                    so.inter_op_num_threads = int(inter)
                except Exception:
                    pass
            # enable graph optimizations when available
            if hasattr(onnxruntime, "GraphOptimizationLevel"):
                try:
                    so.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
                except Exception:
                    # If unavailable, skip optimization setting for compatibility.
                    pass

            # Allow overriding options from constructor
            for k, v in self._session_options_cfg.items():
                try:
                    setattr(so, k, v)
                except Exception:
                    # ignore unknown options for MVP
                    pass

            # locate first .onnx file under model_dir/onnx
            onnx_dir = os.path.join(self._model_dir, "onnx")
            if not os.path.isdir(onnx_dir):
                raise InferenceError(f"ONNX model directory not found: {onnx_dir}")
            files = sorted(f for f in os.listdir(onnx_dir) if f.endswith(".onnx"))
            if not files:
                raise InferenceError(f"No .onnx model found in {onnx_dir}")
            model_path = os.path.join(onnx_dir, files[0])

            # create session
            sess = onnxruntime.InferenceSession(model_path, sess_options=so)
            self._session = sess
            self.ready = True
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError("Failed to create ONNX InferenceSession") from exc

    async def predict(self, text: str, timeout_ms: int) -> List[TokenLabel]:
        if not self.ready or self._session is None:
            raise RuntimeNotReady("ONNX runtime not ready")

        # Minimal tokenizer fallback: single token spanning entire text
        offsets: List[Tuple[int, int]] = [(0, len(text))]
        prepared_inputs: Dict[str, Any] = {"text": text, "offsets": offsets}
        # store input text for mapping stage
        try:
            task = asyncio.to_thread(self._run_inference_sync, prepared_inputs)
            raw = await asyncio.wait_for(task, timeout=timeout_ms / 1000.0)
        except asyncio.TimeoutError as e:
            raise InferenceTimeout(f"Inference exceeded timeout of {timeout_ms}ms") from e
        except Exception as e:
            raise InferenceError("Runtime error during inference") from e

        # map raw outputs to TokenLabel list
        try:
            toks = self._map_outputs_to_tokenlabels(raw, offsets, text)
            return toks
        except Exception as e:
            raise InferenceError("Failed to map ONNX outputs") from e

    def _run_inference_sync(self, inputs: Dict[str, Any]) -> Any:
        """Synchronous call into onnx InferenceSession.run. Executed in a thread."""
        # For MVP we call session.run(None, feeds) and return raw outputs
        if self._session is None:
            raise RuntimeNotReady("Session is not initialized")
        # Build minimal input feed expected by model; allow tests to mock behavior
        feed = {"input_text": inputs.get("text"), "offsets": inputs.get("offsets")}
        # session.run signature: run(output_names, input_feed)
        return self._session.run(None, feed)

    def _map_outputs_to_tokenlabels(self, raw_outputs: Any, offsets: List[Tuple[int, int]]) -> List[TokenLabel]:
        """
        Accepts several raw formats:
        - list/tuple of label ids (ints) length == len(offsets)
        - list of logits per token -> pick argmax
        - dict with key "labels" -> list of ids
        - anything else: raise
        """
        labels_seq: List[str] = list(self._labels)
        # normalize
        ids: Optional[List[int]] = None
        if isinstance(raw_outputs, dict):
            if "labels" in raw_outputs:
                ids = list(raw_outputs["labels"])
            elif "logits" in raw_outputs:
                raw = raw_outputs["logits"]
                ids = [int(max(range(len(r)), key=lambda i: r[i])) for r in raw]
        elif isinstance(raw_outputs, (list, tuple)):
            # Could be nested logits or flat ids
            if len(raw_outputs) == len(offsets) and all(isinstance(x, int) for x in raw_outputs):
                ids = list(raw_outputs)
            else:
                # assume logits: list of lists
                try:
                    ids = [int(max(range(len(r)), key=lambda i: r[i])) for r in raw_outputs]
                except Exception:
                    ids = None

        if ids is None:
            raise InferenceError("Unrecognized ONNX output format")

        # Map ids to TokenLabel using offsets
        results: List[TokenLabel] = []
        n = min(len(offsets), len(ids))
        for (start, end), idx in zip(offsets[:n], ids[:n], strict=True):
            try:
                label_str = labels_seq[int(idx)]
            except Exception:
                label_str = "O"
            # Map to Label enum if possible
            try:
                label_enum = Label[label_str]
            except Exception:
                # fallback to value-based lookup
                try:
                    label_enum = Label(label_str)
                except Exception:
                    label_enum = Label.O
            txt = "" if start >= end else (self._last_input_text[start:end] if self._last_input_text is not None else "")
            # Build TokenLabel from app.model.types
            results.append(TokenLabel(text=txt, start=start, end=end, label=label_enum))

        return results

__all__ = ["OnnxRuntime"]
