import asyncio
import os
import time

import pytest

from app.model import runtime_manager
from app.model.runtime import FakeRuntime
from app.core.settings import get_settings


@pytest.mark.asyncio
async def test_successful_warmup_and_activation(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_STORAGE_PATH", str(tmp_path))
    # ensure settings are reloaded with test path
    get_settings.cache_clear()

    model_id = "testmodel"
    version_dir = tmp_path / model_id / "v1"
    version_dir.mkdir(parents=True, exist_ok=True)

    # set runtime factory to quick fake runtime
    def factory(backend, _vd, _labels):
        return FakeRuntime(name="fake-v1", latency_ms=0, model_id=model_id, backend=backend)

    runtime_manager.set_runtime_factory(factory)

    res = runtime_manager.activate_model(model_id, str(version_dir), "fake", [])
    assert res.get("accepted") is True

    status = await runtime_manager.wait_for_activation(model_id, timeout=5.0)
    assert status["state"] == "ready"

    ar = runtime_manager.get_active_runtime()
    assert ar is not None
    assert getattr(ar, "model_id", None) == model_id

    # check symlink or file content
    current = tmp_path / model_id / "current"
    assert current.exists()
    if current.is_symlink():
        assert current.resolve(strict=True) == version_dir.resolve(strict=True)
    else:
        # fallback: file contains path
        with open(current, "r", encoding="utf-8") as fh:
            txt = fh.read().strip()
        assert txt == str(version_dir)


@pytest.mark.asyncio
async def test_warmup_failure_keeps_old_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_STORAGE_PATH", str(tmp_path))
    get_settings.cache_clear()

    model_id = "mcon"
    # initial successful version
    v1 = tmp_path / model_id / "v1"
    v1.mkdir(parents=True, exist_ok=True)

    runtime_manager.set_runtime_factory(lambda backend, _vd, _labels: FakeRuntime(name="old", latency_ms=0, model_id=model_id, backend=backend))
    runtime_manager.activate_model(model_id, str(v1), "fake", [])
    s1 = await runtime_manager.wait_for_activation(model_id, timeout=5.0)
    assert s1["state"] == "ready"
    old_rt = runtime_manager.get_active_runtime()

    # Now attempt to activate failing runtime
    v2 = tmp_path / model_id / "v2"
    v2.mkdir(parents=True, exist_ok=True)

    def failing_factory(backend, _vd, _labels):
        return FakeRuntime(name="broken", latency_ms=0, raise_on_predict=Exception("boom"), model_id=model_id, backend=backend)

    runtime_manager.set_runtime_factory(failing_factory)
    res = runtime_manager.activate_model(model_id, str(v2), "fake", [])
    assert res.get("accepted") is True
    s2 = await runtime_manager.wait_for_activation(model_id, timeout=5.0)
    assert s2["state"] == "failed"

    # active runtime should still be the old one
    assert runtime_manager.get_active_runtime() is old_rt


@pytest.mark.asyncio
async def test_concurrent_predictions_survive_swap(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_STORAGE_PATH", str(tmp_path))
    get_settings.cache_clear()

    model_id = "concurrency"
    v1 = tmp_path / model_id / "v1"
    v1.mkdir(parents=True, exist_ok=True)

    # initial runtime with latency so predictions overlap activation
    runtime_manager.set_runtime_factory(lambda backend, _vd, _labels: FakeRuntime(name="oldrt", latency_ms=200, model_id=model_id, backend=backend))
    runtime_manager.activate_model(model_id, str(v1), "fake", [])
    await runtime_manager.wait_for_activation(model_id, timeout=5.0)
    old_rt = runtime_manager.get_active_runtime()

    # start several concurrent predict tasks that capture runtime identity and run prediction
    results = []

    async def worker(idx):
        rt = runtime_manager.get_active_runtime()
        results.append(("start", idx, rt.name))
        await rt.predict("hello", timeout_ms=1000)
        results.append(("done", idx, rt.name))

    # start N workers
    tasks = [asyncio.create_task(worker(i)) for i in range(5)]
    await asyncio.sleep(0)

    # shortly after, activate new runtime which will swap
    v2 = tmp_path / model_id / "v2"
    v2.mkdir(parents=True, exist_ok=True)
    runtime_manager.set_runtime_factory(lambda backend, _vd, _labels: FakeRuntime(name="newrt", latency_ms=0, model_id=model_id, backend=backend))
    runtime_manager.activate_model(model_id, str(v2), "fake", [])
    await runtime_manager.wait_for_activation(model_id, timeout=5.0)

    # wait for all workers
    await asyncio.gather(*tasks)

    # ensure workers started before swap used old runtime name
    starts = [r for r in results if r[0] == "start"]
    dones = [r for r in results if r[0] == "done"]
    assert not any(r[0] == "error" for r in results)
    assert len(dones) == 5
    assert all(s[2] == old_rt.name for s in starts)
    assert all(d[2] == old_rt.name for d in dones)

    # active runtime should now be newrt
    assert runtime_manager.get_active_runtime().name == "newrt"

@pytest.mark.asyncio
async def test_default_factory_wires_real_onnx_runtime(monkeypatch, tmp_path):
    created = {}

    class DummyOnnxRuntime:
        def __init__(self, model_dir, labels):
            created['model_dir'] = model_dir
            created['labels'] = list(labels)
            self.ready = True
            self.model_id = None
            self.backend = 'onnx'

    monkeypatch.setattr('app.model.onnx_runtime.OnnxRuntime', DummyOnnxRuntime, raising=False)

    # include a legacy label variant to ensure normalization happens
    labels = ["TYPE", "I-TYPE", "O"]
    rt = runtime_manager._default_runtime_factory('onnx', str(tmp_path), labels)

    assert isinstance(rt, DummyOnnxRuntime)
    assert created.get('model_dir') == str(tmp_path)
    assert created.get('labels') == ["B-TYPE", "I-TYPE", "O"]
