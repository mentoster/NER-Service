import pytest

from app.model.runtime import FakeRuntime, InferenceTimeout, RuntimeNotReady, InferenceError
from app.model.types import TokenLabel, Label

@pytest.mark.asyncio
async def test_fake_runtime_predict_returns_tokenlabels():
    tokens = [
        TokenLabel(text="Milk", start=0, end=4, label=Label.BRAND),
        TokenLabel(text="2%", start=5, end=7, label=Label.PERCENT),
    ]
    runtime = FakeRuntime(latency_ms=0, tokens=tokens)
    result = await runtime.predict("Milk 2%", timeout_ms=1000)
    assert isinstance(result, list)
    assert len(result) == 2
    for expect, got in zip(tokens, result, strict=True):
        assert got.text == expect.text
        assert got.start == expect.start
        assert got.end == expect.end
        assert got.label == expect.label

@pytest.mark.asyncio
async def test_predict_timeout_raises_InferenceTimeout():
    runtime = FakeRuntime(latency_ms=200)
    with pytest.raises(InferenceTimeout):
        await runtime.predict("slow text", timeout_ms=50)

@pytest.mark.asyncio
async def test_runtime_not_ready_raises_RuntimeNotReady():
    runtime = FakeRuntime(ready=False)
    with pytest.raises(RuntimeNotReady):
        await runtime.predict("x", timeout_ms=1000)

@pytest.mark.asyncio
async def test_inference_error_propagation():
    runtime = FakeRuntime(raise_on_predict=RuntimeError("boom"))
    with pytest.raises(InferenceError):
        await runtime.predict("x", timeout_ms=1000)
