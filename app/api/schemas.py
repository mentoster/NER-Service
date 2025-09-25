"""Pydantic v2 API schemas and OpenAPI examples for NER service."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional, Literal

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator
from app.model.types import Label

from app.core.settings import get_settings

# Lightweight reference to runtime-configured limits (read at validation time)
# Avoid importing heavy ML runtime modules here.
def _get_max_input_len() -> int:
    try:
        return get_settings().MAX_INPUT_LEN
    except Exception:
        # Fallback for tests/import-time when settings may not be fully configured
        return 4096


class PredictRequest(BaseModel):
    """
    Request for public prediction endpoint.
    - input: user-provided string (trimmed). Validation against MAX_INPUT_LEN is done at validation time
      to avoid tying class definition to runtime settings.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"input": "яблочный сок 1.5 л 4%"}
        }
    )

    input: str = Field(..., description="Input string to analyze")

    @field_validator("input", mode="before")
    @classmethod
    def _strip_input(cls, v):
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("input")
    @classmethod
    def _validate_length(cls, v: str):
        max_len = _get_max_input_len()
        if len(v) > max_len:
            raise ValueError(f"input length must be <= {max_len}")
        return v


class Span(BaseModel):
    """
    Single entity span with character indices (end_index is exclusive).
    """
    model_config = ConfigDict(
        json_schema_extra={"example": {"start_index": 0, "end_index": 12, "entity": "B-VOLUME"}}
    )

    start_index: int = Field(..., ge=0, description="Inclusive start index (characters)")
    end_index: int = Field(..., gt=0, description="Exclusive end index (characters)")
    entity: Label = Field(..., description="Entity tag in BIO format")

    @field_validator("end_index")
    @classmethod
    def _check_indices(cls, v, info):
        # Ensure end_index > start_index handled in instance-level validator if needed.
        return v

    @model_validator(mode="after")
    def _check_bounds(self):
        if self.end_index <= self.start_index:
            raise ValueError("end_index must be greater than start_index")
        return self



class HealthResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ok",
                "runtime_ready": True,
                "model_id": "model-v1",
                "backend": "onnx",
                "uptime_s": 12.34,
                "details": None,
            }
        }
    )

    status: Literal["ok", "degraded"]
    runtime_ready: bool = Field(..., description="Whether the active runtime is ready for inference")
    model_id: Optional[str] = None
    backend: Optional[str] = None
    uptime_s: float = Field(..., ge=0.0)
    details: Optional[str] = Field(None, description="Optional readiness detail code")


class AdminLoginRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"api_key": "REDACTED_API_KEY"}})
    api_key: str = Field(..., description="Admin API key")


class AdminMeResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"role": "admin"}})
    role: Literal["admin"] = Field("admin")


class ModelItem(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "model-v1",
                "backend": "onnx",
                "size": 12345678,
                "checksum": "sha256:deadbeef",
                "is_active": False,
                "uploaded_at": "2025-01-01T12:00:00Z",
                "notes": "Initial upload",
            }
        }
    )

    id: str
    backend: Literal["onnx", "hf"]
    size: int
    checksum: str
    is_active: bool
    uploaded_at: datetime
    notes: Optional[str] = None


class ActivateRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"model_id": "model-v1"}})
    model_id: str


class ActivateAccepted(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"accepted": True, "state": "warming"}})
    accepted: bool
    state: Literal["warming"]


class ModelStatus(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {"state": "ready", "errors": [], "activated_at": "2025-01-01T12:00:00Z"}
        }
    )
    state: Literal["ready", "warming", "failed"]
    errors: List[str] = Field(default_factory=list)
    activated_at: Optional[datetime] = None


class TestPredictRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"input": "молоко 1л", "debug": True}})
    input: str
    debug: Optional[bool] = Field(False, description="If true, return extended telemetry")


class TestPredictResponse(BaseModel):
    """
    Test predict response: spans + telemetry.
    """
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "spans": [{"start_index": 0, "end_index": 6, "entity": "B-TYPE"}],
                "latency_ms": 12.3,
                "model_id": "model-abc",
                "backend": "onnx",
                "debug": {"token_labels": [{"text": "молоко", "start": 0, "end": 6, "label": "B-TYPE"}], "token_count": 1},
            }
        }
    )

    spans: List[Span]
    latency_ms: float = Field(..., ge=0.0)
    model_id: Optional[str] = None
    backend: Optional[str] = None
    debug: Optional[dict] = None


class PredictLogEntry(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "timestamp": "2025-01-01T10:00:00.123",
                "request_id": "c1f9d5d4-5f6f-4a1a-9d1b-123456789abc",
                "client_ip": "203.0.113.10",
                "forwarded_for": "198.51.100.1",
                "model_id": "model-v1",
                "backend": "onnx",
                "status_code": 200,
                "latency_ms": 42.7,
                "input_sha256": "a5f1d0...",
                "input_preview": "молоко пастеризованное",
                "error_code": None,
                "response_size": 512,
            }
        }
    )

    timestamp: datetime
    request_id: str
    client_ip: Optional[str] = None
    forwarded_for: Optional[str] = None
    model_id: Optional[str] = None
    backend: Optional[str] = None
    status_code: int
    latency_ms: float
    input_sha256: str
    input_preview: Optional[str] = None
    error_code: Optional[str] = None
    response_size: int


class PredictLogListResponse(BaseModel):
    entries: List[PredictLogEntry]
    next_cursor: Optional[str] = None
    has_more: bool = False


class ErrorInfo(BaseModel):
    code: str
    message: str

    model_config = ConfigDict(json_schema_extra={"example": {"code": "invalid_input", "message": "input too long"}})


class ErrorEnvelope(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"error": {"code": "err", "message": "msg"}}})
    error: ErrorInfo


# Small example used by admin submission docs (OpenAPI-friendly string example)
SUBMISSION_CSV_EXAMPLE = "id;search_query\n1;молоко 1л\n2;йогурт 0.5л\n"

# Export names
__all__ = [
    "ActivateAccepted",
    "ActivateRequest",
    "AdminLoginRequest",
    "AdminMeResponse",
    "ErrorEnvelope",
    "HealthResponse",
    "ModelItem",
    "ModelStatus",
    "PredictLogEntry",
    "PredictLogListResponse",
    "PredictRequest",
    "Span",
    "TestPredictRequest",
    "TestPredictResponse",
]
