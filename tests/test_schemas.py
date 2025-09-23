# Tests for API schemas and error envelope
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.api import schemas
from app.api.errors import make_error


def test_predict_request_valid_and_too_long(monkeypatch):
    # Make settings small for deterministic validation
    monkeypatch.setattr(schemas, "get_settings", lambda: SimpleNamespace(MAX_INPUT_LEN=5))
    # valid
    pr = schemas.PredictRequest.model_validate({"input": "abc"})
    assert pr.input == "abc"
    # empty string -> allowed (strip makes it empty); no error here, higher-level handler may return []
    pr2 = schemas.PredictRequest.model_validate({"input": "   "})
    assert pr2.input == ""
    # too long
    with pytest.raises(ValidationError) as exc:
        schemas.PredictRequest.model_validate({"input": "abcdef"})
    assert "input length must be <=" in str(exc.value)


def test_span_serialization_and_enum_enforcement():
    s = schemas.Span.model_validate({"start_index": 0, "end_index": 3, "entity": "B-BRAND"})
    dumped = s.model_dump()
    assert dumped["entity"] == "B-BRAND"
    assert dumped["start_index"] == 0
    assert dumped["end_index"] == 3
    with pytest.raises(ValidationError):
        schemas.Span.model_validate({"start_index": 0, "end_index": 2, "entity": "UNKNOWN"})


def test_error_envelope_shape_and_compatibility():
    err = make_error("invalid_input", "input too long")
    assert isinstance(err, dict)
    assert "error" in err and "code" in err["error"] and "message" in err["error"]
    # Validate using ErrorEnvelope model
    env = schemas.ErrorEnvelope.model_validate(err)
    assert env.error.code == "invalid_input"
    assert env.error.message == "input too long"


def test_test_predict_response_serialization():
    span = schemas.Span.model_validate({"start_index": 0, "end_index": 5, "entity": "B-TYPE"})
    resp = schemas.TestPredictResponse.model_validate(
        {"spans": [span.model_dump()], "latency_ms": 12.3, "model_id": "m1", "backend": "onnx"}
    )
    dumped = resp.model_dump()
    assert "spans" in dumped and isinstance(dumped["spans"], list)
    assert dumped["latency_ms"] == 12.3
    assert dumped["model_id"] == "m1"
    assert dumped["backend"] == "onnx"
