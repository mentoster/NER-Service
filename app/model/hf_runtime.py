"""
app/model/hf_runtime.py

Minimal HuggingFace / PyTorch runtime implementation for NER (HFRuntime).

Expected model bundle layout (relative to model_dir):
- manifest.json           # optional, may contain "seq_len" or "max_seq_len"
- labels.json             # JSON array of label names, e.g. ["TYPE","BRAND","VOLUME","PERCENT","O"]
- tokenizer/              # HF tokenizer folder (fast tokenizer recommended)
- hf/                     # HF model folder (weights/config) for AutoModelForTokenClassification

Design notes / constraints:
- Heavy dependencies (`transformers`, `torch`, `numpy`) are imported lazily during model load / predict.
- Uses `tokenizer.encode_plus(..., return_offsets_mapping=True)` from fast tokenizers to obtain token -> char offsets.
- Uses `torch.inference_mode()` and disables gradients when running model.
- Predict is async-friendly and enforces `timeout_ms` using `asyncio.to_thread` + `asyncio.wait_for`.
- Errors are mapped to the project's `RuntimeNotReady`, `InferenceTimeout`, and `InferenceError` exceptions.
"""
from __future__ import annotations

import asyncio
import json
import os
from typing import List, Optional, Sequence

from app.model.runtime import BaseRuntime, InferenceError, InferenceTimeout, RuntimeNotReady
from app.model.types import TokenLabel, Label
from app.core.settings import get_settings

_SETTINGS = get_settings()

class HFRuntime(BaseRuntime):
    """Minimal HuggingFace/Torch runtime for token classification.

    Parameters:
        model_dir: path to extracted model bundle directory. Expects:
            - tokenizer/ (for AutoTokenizer.from_pretrained)
            - hf/        (for AutoModelForTokenClassification.from_pretrained)
            - labels.json
            - manifest.json (optional)
        model_id: optional identifier for the runtime instance (for telemetry)
    """

    def __init__(self, model_dir: str, model_id: Optional[str] = None) -> None:
        self._model_dir = model_dir
        self._model_id = model_id
        self._tokenizer = None
        self._model = None
        self._labels: List[str] = []
        self._max_seq_len = int(_SETTINGS.MAX_INPUT_LEN)
        self._ready = False
        # lazy imports stored here after load
        self._transformers = None
        self._torch = None

        try:
            self._load_bundle()
            self._ready = True
        except Exception as exc:
            # Surface load-time errors as InferenceError to match contract
            raise InferenceError(f"Failed to load HF runtime: {exc}") from exc

    # BaseRuntime properties
    @property
    def name(self) -> str:
        return "hf"

    @property
    def labels(self) -> Sequence[str]:
        return list(self._labels)

    @property
    def max_seq_len(self) -> int:
        return int(self._max_seq_len)

    def _load_bundle(self) -> None:
        """Load labels, manifest and initialize tokenizer and model.

        Heavy libraries (`transformers`, `torch`) are imported here to keep module import-light.
        """
        # Load labels.json
        labels_path = os.path.join(self._model_dir, "labels.json")
        if not os.path.exists(labels_path):
            raise FileNotFoundError(f"labels.json not found at {labels_path}")
        with open(labels_path, "r", encoding="utf-8") as fh:
            labels = json.load(fh)
        if not isinstance(labels, list) or not all(isinstance(l, str) for l in labels):
            raise ValueError("labels.json must be a JSON array of strings")
        self._labels = labels

        # Load manifest for seq_len if present
        manifest_path = os.path.join(self._model_dir, "manifest.json")
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as fh:
                    manifest = json.load(fh)
                seq_len = manifest.get("seq_len") or manifest.get("max_seq_len")
                if seq_len:
                    self._max_seq_len = int(seq_len)
            except Exception:
                # ignore manifest parse errors; fall back to settings/defaults
                pass

        # Lazy import heavy libs
        try:
            import importlib
            self._transformers = importlib.import_module("transformers")
            self._torch = importlib.import_module("torch")
        except Exception as exc:
            raise ImportError("Required ML libraries (transformers/torch) are not available") from exc

        # Initialize tokenizer and model from expected subfolders
        tok_dir = os.path.join(self._model_dir, "tokenizer")
        model_dir = os.path.join(self._model_dir, "hf")

        try:
            # Use fast tokenizer when available
            self._tokenizer = self._transformers.AutoTokenizer.from_pretrained(tok_dir, use_fast=True)
        except Exception as exc:
            raise RuntimeError(f"Failed to load tokenizer from {tok_dir}: {exc}") from exc

        try:
            self._model = self._transformers.AutoModelForTokenClassification.from_pretrained(model_dir)
            # Put model to eval mode
            try:
                if hasattr(self._model, "eval"):
                    self._model.eval()
            except Exception:
                pass
        except Exception as exc:
            raise RuntimeError(f"Failed to load HF model from {model_dir}: {exc}") from exc

    async def predict(self, text: str, timeout_ms: int) -> List[TokenLabel]:
        if not self._ready or self._model is None or self._tokenizer is None:
            raise RuntimeNotReady("HF runtime is not ready")

        timeout_s = (timeout_ms or _SETTINGS.PREDICT_TIMEOUT_MS) / 1000.0

        # Prepare tokenization and input tensors in thread (tokenizers may be non-async safe)
        def _prepare_inputs():
            # encode_plus for fast tokenizers with offsets
            enc = self._tokenizer.encode_plus(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=self._max_seq_len,
                return_tensors="pt",
            )
            return enc

        try:
            enc = await asyncio.to_thread(_prepare_inputs)
        except Exception as exc:
            raise InferenceError("Tokenization failed") from exc

        # offsets mapping lives in enc["offset_mapping"]
        offsets = enc.get("offset_mapping")
        if offsets is None:
            # some tokenizers place offsets under 'offset_mapping' as list; normalize
            offsets = []
        # Ensure offsets is a plain Python list for iteration
        try:
            # If offsets is a tensor-like or nested list/tuple, convert
            offsets_list = offsets.tolist() if hasattr(offsets, "tolist") else list(offsets)
        except Exception:
            # best effort fallback
            offsets_list = list(offsets)

        # Run model in a thread under torch.inference_mode and respect timeout
        async def _run_model_in_thread():
            def _run():
                torch = self._torch
                try:
                    # disable grad and use inference mode where available
                    inference_ctx = getattr(torch, "inference_mode", None)
                    no_grad_ctx = getattr(torch, "no_grad", None)
                    if inference_ctx is not None:
                        ctx = inference_ctx()
                    elif no_grad_ctx is not None:
                        ctx = no_grad_ctx()
                    else:
                        # fallback: dummy context
                        from contextlib import nullcontext
                        ctx = nullcontext()
                    with ctx:
                        outputs = self._model(**enc)
                        logits = getattr(outputs, "logits", outputs)
                        # Normalize logits to numpy array
                        if hasattr(logits, "detach"):
                            arr = logits.detach().cpu().numpy()
                        elif hasattr(logits, "numpy"):
                            arr = logits.numpy()
                        else:
                            import numpy as _np
                            arr = _np.asarray(logits)
                        return arr
                except Exception as e:
                    # raise to be caught by outer coroutine
                    raise

            return await asyncio.to_thread(_run)

        try:
            logits_arr = await asyncio.wait_for(_run_model_in_thread(), timeout=timeout_s)
        except asyncio.TimeoutError as e:
            raise InferenceTimeout(f"Inference exceeded timeout of {int(timeout_s*1000)}ms") from e
        except Exception as e:
            raise InferenceError("Model inference failed") from e

        # logits_arr expected shape: (batch=1, seq_len, num_labels)
        try:
            import numpy as np
            arr = np.asarray(logits_arr)
            if arr.ndim != 3 or arr.shape[0] != 1:
                raise ValueError("Unexpected logits shape from model")
            seq_len = arr.shape[1]
            num_labels = arr.shape[2]
            # argmax over labels for each token
            pred_indices = arr.argmax(axis=2)[0]  # shape (seq_len,)
        except Exception as exc:
            raise InferenceError("Failed to process model logits") from exc

        # Build TokenLabel list using offsets mapping. offsets_list expected length == seq_len or >=
        token_labels: List[TokenLabel] = []
        # offsets_list entries are usually (start, end) tuples; they may include special tokens with (0,0)
        for idx in range(min(len(offsets_list), len(pred_indices))):
            off = offsets_list[idx]
            # normalize tuple-like
            try:
                start, end = int(off[0]), int(off[1])
            except Exception:
                # skip malformed offset
                continue
            # skip special tokens / empty spans
            if start >= end:
                continue
            label_idx = int(pred_indices[idx])
            label_name = self._labels[label_idx] if 0 <= label_idx < len(self._labels) else "O"
            # Map to Label enum if possible, else default to O
            try:
                label_enum = Label[label_name]
            except Exception:
                label_enum = Label.O
            # extract substring for convenience (Unicode-safe)
            try:
                substring = text[start:end]
            except Exception:
                substring = ""
            token_labels.append(TokenLabel(text=substring, start=start, end=end, label=label_enum))

        return token_labels

__all__ = ["HFRuntime"]
