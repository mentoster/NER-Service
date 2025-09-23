# tests/test_onnx_runtime.py
import sys
import types
import asyncio
import time
from typing import Any, Dict, Optional

import pytest

from app.model.onnx_runtime import OnnxRuntime
from app.model.runtime import InferenceTimeout, InferenceError
from app.model.types import Label


def _make_fake_onnxruntime(monkeypatch, session_run=None, capture_so: Optional[Dict[str, Any]] = None):
    """
    Insert a fake `onnxruntime` module into sys.modules.

    - SessionOptions: simple object with attributes we set in runtime
    - InferenceSession: captures sess_options and exposes run()
    """
    mod = types.SimpleNamespace()

    class SessionOptions:
        def __init__(self):
            self.intra_op_num_threads = None
            self.inter_op_num_threads = None
            self.graph_optimization_level = None

    mod.SessionOptions = SessionOptions

    class GraphOptimizationLevel:
        ORT_ENABLE_BASIC = 1

    mod.GraphOptimizationLevel = GraphOptimizationLevel

    class InferenceSession:
        def __init__(self, path, sess_options=None):
            # capture sess_options for assertions
            if capture_so is not None:
                capture_so["so"] = sess_options
            # store provided run behavior
            self._run = session_run or (lambda _output_names, _input_feed: [])
            self._path = path
            self._sess_options = sess_options

        def run(self, output_names, input_feed):
            return self._run(output_names, input_feed)

    mod.InferenceSession = InferenceSession

    monkeypatch.setitem(sys.modules, "onnxruntime", mod)
    return mod


def _make_model_dir(tmp_path):
    model_dir = tmp_path / "model_v"
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    # create dummy .onnx file name
    (onnx_dir / "model.onnx").write_text("dummy")
    return str(model_dir)


def test_session_creation_applies_threading_options(monkeypatch, tmp_path):
    capture = {}
    model_dir = _make_model_dir(tmp_path)

    # Provide fake settings object via get_settings used by the module
    class S:
        ONNX_INTRA_OP_THREADS = 3
        ONNX_INTER_OP_THREADS = 5

    monkeypatch.setattr("app.model.onnx_runtime.get_settings", lambda: S())

    _make_fake_onnxruntime(monkeypatch, capture_so=capture)

    rt = OnnxRuntime(model_dir=model_dir, labels=[label.value for label in Label])
    asyncio.run(rt.load_session())

    so = capture.get("so")
    assert so is not None, "SessionOptions was not captured"
    assert so.intra_op_num_threads == 3
    assert so.inter_op_num_threads == 5


def test_predict_returns_tokenlabels(monkeypatch, tmp_path):
    # session.run returns a flat list of label ids (one id per token)
    def fake_run(_output_names, _input_feed):
        # For MVP tokenization produces a single token spanning whole text,
        # so return a single id pointing to "B-TYPE" (index 0)
        return [0]

    model_dir = _make_model_dir(tmp_path)
    _make_fake_onnxruntime(monkeypatch, session_run=fake_run)

    rt = OnnxRuntime(model_dir=model_dir, labels=[label.value for label in Label])
    asyncio.run(rt.load_session())

    tokens = asyncio.run(rt.predict("hello", timeout_ms=1000))
    assert isinstance(tokens, list)
    assert len(tokens) == 1
    t = tokens[0]
    assert t.start == 0 and t.end == 5
    assert t.label == Label.B_TYPE


def test_predict_timeout_raises_InferenceTimeout(monkeypatch, tmp_path):
    # create model + fake onnx that provides a session (we won't use its run)
    model_dir = _make_model_dir(tmp_path)
    _make_fake_onnxruntime(monkeypatch, session_run=lambda _output, _input: [0])

    rt = OnnxRuntime(model_dir=model_dir, labels=[label.value for label in Label])
    asyncio.run(rt.load_session())

    # Replace the synchronous runner with a slow function to trigger timeout
    def slow_run(_self, _inputs):
        time.sleep(0.2)
        return [0]

    monkeypatch.setattr(OnnxRuntime, "_run_inference_sync", slow_run)

    with pytest.raises(InferenceTimeout):
        asyncio.run(rt.predict("x", timeout_ms=10))


def test_predict_maps_runtime_errors_to_InferenceError(monkeypatch, tmp_path):
    # session.run raises an error
    def raising_run(_output_names, _input_feed):
        raise RuntimeError("session failed")

    model_dir = _make_model_dir(tmp_path)
    _make_fake_onnxruntime(monkeypatch, session_run=raising_run)

    rt = OnnxRuntime(model_dir=model_dir, labels=[label.value for label in Label])
    asyncio.run(rt.load_session())

    with pytest.raises(InferenceError):
        asyncio.run(rt.predict("abc", timeout_ms=1000))


def test_predict_maps_bio_labels(monkeypatch, tmp_path):
    expected_label = getattr(Label, 'B_TYPE', None)
    assert expected_label is not None, 'Label.B_TYPE missing'

    def fake_run(_output_names, _input_feed):
        return [0]

    model_dir = _make_model_dir(tmp_path)
    _make_fake_onnxruntime(monkeypatch, session_run=fake_run)

    labels = [label.value for label in Label]
    rt = OnnxRuntime(model_dir=model_dir, labels=labels)
    asyncio.run(rt.load_session())

    tokens = asyncio.run(rt.predict('milk', timeout_ms=1000))
    assert tokens and tokens[0].label is expected_label
