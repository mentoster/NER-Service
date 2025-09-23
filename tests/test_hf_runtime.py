import os
import sys
import json
import time
import types
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

from app.model.runtime import InferenceTimeout, InferenceError
import app.model.runtime_manager as runtime_manager
from app.model.types import Label

# Ensure pytest-asyncio is available when running tests; use asyncio.run where needed
import asyncio

# Helper to install fake modules into sys.modules
def _inject_fake_transformers(fake_tokenizer, fake_model):
    mod = types.ModuleType("transformers")
    class AutoTokenizer:
        @staticmethod
        def from_pretrained(_path, **_kwargs):
            return fake_tokenizer

    class AutoModelForTokenClassification:
        @staticmethod
        def from_pretrained(_path, **_kwargs):
            return fake_model
    mod.AutoTokenizer = AutoTokenizer
    mod.AutoModelForTokenClassification = AutoModelForTokenClassification
    sys.modules["transformers"] = mod

def _inject_fake_torch():
    mod = types.ModuleType("torch")
    # Provide inference_mode and no_grad context managers (nullcontext is fine)
    from contextlib import nullcontext
    mod.inference_mode = lambda : nullcontext()
    mod.no_grad = lambda : nullcontext()
    sys.modules["torch"] = mod

def _cleanup_fake_modules():
    for name in ("transformers", "torch"):
        if name in sys.modules:
            del sys.modules[name]

@pytest.mark.asyncio
async def test_predict_returns_tokenlabels():
    # Text and tokenization expectations
    text = "яблоко 1 л"
    # Create temp model bundle
    with tempfile.TemporaryDirectory() as model_dir:
        # labels.json - index order must match logits axis
        labels = [
            Label.B_TYPE.value,
            Label.I_TYPE.value,
            Label.B_BRAND.value,
            Label.I_BRAND.value,
            Label.B_VOLUME.value,
            Label.I_VOLUME.value,
            Label.B_PERCENT.value,
            Label.I_PERCENT.value,
            Label.O.value,
        ]
        with open(os.path.join(model_dir, "labels.json"), "w", encoding="utf-8") as fh:
            json.dump(labels, fh)

        # Dummy tokenizer: whitespace split producing offsets
        class FakeTokenizer:
            def encode_plus(self, txt, **_kwargs):
                parts = []
                idx = 0
                for part in txt.split(" "):
                    start = idx
                    end = idx + len(part)
                    parts.append((start, end))
                    idx = end + 1
                # return simple dict; model ignores input_ids
                return {"offset_mapping": parts, "input_ids": [1] * len(parts)}
        fake_tokenizer = FakeTokenizer()

        # Fake model returns logits such that second token is VOLUME (index 2)
        def make_logits(enc):
            seq_len = len(enc.get("input_ids", []))
            num_labels = len(labels)
            arr = np.zeros((1, seq_len, num_labels), dtype=float)
            # mark first token as B-TYPE (idx 0), second as B-VOLUME (idx 4), others O (last index)
            for i in range(seq_len):
                if i == 0:
                    arr[0, i, 0] = 10.0
                elif i == 1:
                    arr[0, i, 4] = 10.0
                else:
                    arr[0, i, -1] = 10.0
            return arr
        class FakeModel:
            def __call__(self, **kwargs):
                return SimpleNamespace(logits=make_logits(kwargs))
        fake_model = FakeModel()

        # Inject fake libs before instantiation
        _inject_fake_transformers(fake_tokenizer, fake_model)
        _inject_fake_torch()
        try:
            from app.model.hf_runtime import HFRuntime
            rt = HFRuntime(model_dir=model_dir, model_id="test-model")
            # Run predict
            token_labels = await rt.predict(text, timeout_ms=2000)
        finally:
            _cleanup_fake_modules()

        # Validate returned TokenLabel list
        # We expect tokens for non-O labels: first (B-TYPE) and second (B-VOLUME)
        assert any(t.label == Label.B_TYPE for t in token_labels)
        assert any(t.label == Label.B_VOLUME for t in token_labels)
        # Find token with B-VOLUME and check offsets map to substring "1"
        vol_tokens = [t for t in token_labels if t.label == Label.B_VOLUME]
        assert len(vol_tokens) == 1
        vol = vol_tokens[0]
        assert text[vol.start:vol.end] == "1" or text[vol.start:vol.end].strip() == "1"

@pytest.mark.asyncio
async def test_predict_timeout_raises_InferenceTimeout():
    text = "быстро медленно"
    with tempfile.TemporaryDirectory() as model_dir:
        labels = [label.value for label in Label]
        with open(os.path.join(model_dir, "labels.json"), "w", encoding="utf-8") as fh:
            json.dump(labels, fh)

        class FakeTokenizer:
            def encode_plus(self, txt, **_kwargs):
                parts = []
                idx = 0
                for part in txt.split(" "):
                    start = idx
                    end = idx + len(part)
                    parts.append((start, end))
                    idx = end + 1
                return {"offset_mapping": parts, "input_ids": [1] * len(parts)}

        fake_tokenizer = FakeTokenizer()

        # Slow model: sleep longer than timeout
        SLOW_MODEL_DELAY_MS = 200

        class SlowModel:
            def __call__(self, **kwargs):
                time.sleep(SLOW_MODEL_DELAY_MS / 1000)
                seq_len = len(kwargs.get("input_ids", []))
                num_labels = len(labels)
                arr = np.zeros((1, seq_len, num_labels), dtype=float)
                arr[..., -1] = 1.0
                return SimpleNamespace(logits=arr)

        fake_model = SlowModel()

        _inject_fake_transformers(fake_tokenizer, fake_model)
        _inject_fake_torch()
        try:
            from app.model.hf_runtime import HFRuntime
            rt = HFRuntime(model_dir=model_dir, model_id="slow-model")
            with pytest.raises(InferenceTimeout):
                await rt.predict(text, timeout_ms=50)  # 50 ms -> should timeout
        finally:
            _cleanup_fake_modules()

def test_model_load_failure_raises_InferenceError():
    # Missing labels.json should surface as InferenceError during construction
    with tempfile.TemporaryDirectory() as model_dir:
        # do not create labels.json
        # Ensure transformers/torch are not required because labels read occurs first
        from app.model.hf_runtime import HFRuntime  # import module (no heavy import until instantiation)
        with pytest.raises(InferenceError):
            HFRuntime(model_dir=model_dir, model_id="bad-model")


def test_default_factory_wires_hf_runtime(monkeypatch, tmp_path):
    captured = {}

    class DummyHFRuntime:
        def __init__(self, model_dir, model_id=None):
            captured['model_dir'] = model_dir
            captured['model_id'] = model_id
            self.ready = True
            self.backend = 'hf'

    monkeypatch.setattr('app.model.hf_runtime.HFRuntime', DummyHFRuntime, raising=False)

    labels = ['B-TYPE', 'I-TYPE', 'O']
    runtime = runtime_manager._default_runtime_factory('hf', str(tmp_path), labels)

    assert isinstance(runtime, DummyHFRuntime)
    assert captured['model_dir'] == str(tmp_path)
    assert captured['model_id'] == tmp_path.name
