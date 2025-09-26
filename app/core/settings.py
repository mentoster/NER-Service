"""Application settings loaded from environment (.env supported)."""

from __future__ import annotations

from functools import lru_cache
import json
import logging
import os
from pathlib import Path
from typing import List, Optional, Iterable

from dotenv import load_dotenv
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env if present (does not override existing environment variables)
load_dotenv()


class ConfigurationError(ValueError):
    """Raised when configuration validation fails."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field
        self.message = message


class Settings(BaseSettings):
    "Typed application settings with safe defaults where appropriate."

    # network
    PORT: int = Field(8080, ge=1, le=65535)
    WORKERS: int = Field(1, ge=1)

    # security/admin
    ADMIN_API_KEY: Optional[str] = None
    # Secret used for signing session cookies (optional; falls back to ADMIN_API_KEY when not provided)
    SECRET_KEY: Optional[str] = None
    # Login rate limit (attempts per minute per IP)
    RATE_LIMIT_LOGIN_PER_MIN: int = Field(5, ge=1)

    # session
    SESSION_TTL_H: int = Field(24, ge=1)

    # CORS origins: comma-separated env var supported
    ALLOWED_ORIGINS: List[str] = Field(default_factory=list)
    # Whether CORS should allow credentials (cookie-based admin sessions)
    ALLOW_CORS_CREDENTIALS: bool = Field(False)

    # model storage / backend
    MODEL_STORAGE_PATH: str = Field("/app/models")
    DEFAULT_MODEL_ID: Optional[str] = None
    # Directory where JSONL/rotated logs are stored (used by admin logs endpoint)
    LOG_DIR: str = Field(".")
    MODEL_BACKEND: str = Field("onnx")

    # runtime limits
    MAX_INPUT_LEN: int = Field(4096, ge=1)
    PREDICT_TIMEOUT_MS: int = Field(5000, ge=1)
    PREDICT_THREADPOOL_WORKERS: int = Field(4, ge=1)
    MAX_UPLOAD_MB: int = Field(100, ge=1)

    # logging / observability
    LOG_LEVEL: str = Field("INFO")
    ENABLE_PROMETHEUS: bool = Field(False)
    # Toggle to enable interactive OpenAPI docs (Swagger UI / ReDoc). Default false for safety.
    ENABLE_OPENAPI_UI: bool = Field(False)
    # Toggle regex-based fallback merging with model spans. Tests may override this.
    ENABLE_REGEX_FALLBACK: bool = Field(True)
    # Predict logging controls
    PREDICT_LOGGING_ENABLED: bool = Field(False)
    PREDICT_LOG_DIR: str = Field("./logs/predict")
    PREDICT_LOG_INCLUDE_BODY_PREVIEW: bool = Field(False)
    PREDICT_LOG_PREVIEW_MAX_CHARS: int = Field(120, ge=0)

    # Health / liveness configuration
    # Optional memory usage threshold in megabytes for liveness checks. When set,
    # the liveness probe will attempt to check process RSS and return 503 when
    # the value exceeds this threshold. Left None to disable the memory check.
    HEALTH_MEMORY_THRESHOLD_MB: Optional[int] = None
    # Path for the lightweight liveness endpoint. Tests and container probes will
    # use this path (default: /health/liveness).
    HEALTH_LIVENESS_PATH: str = Field("/health/liveness")

    # Pydantic v2 settings config
    model_config = SettingsConfigDict(case_sensitive=True)

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def _parse_allowed_origins(cls, v):
        """
        Accept either a list or a comma-separated string in the env var.
        Examples:
          ALLOWED_ORIGINS="https://a.com,https://b.com"
        """
        if v is None:
            return []
        if isinstance(v, str):
            candidate = v.strip()
            if not candidate:
                return []
            if candidate.startswith("["):
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, list):
                        return [str(item).strip() for item in parsed if str(item).strip()]
                except json.JSONDecodeError:
                    pass
            parts = [p.strip() for p in candidate.split(",") if p.strip()]
            return parts
        return v

    @field_validator("MODEL_BACKEND", mode="before")
    @classmethod
    def _normalize_backend(cls, v):
        if v is None:
            return "onnx"
        return str(v).lower()

    @field_validator("LOG_LEVEL", mode="before")
    @classmethod
    def _normalize_loglevel(cls, v):
        if v is None:
            return "INFO"
        return str(v).upper()

    @model_validator(mode="after")
    def _fallback_secret_key(self) -> "Settings":
        """Ensure SECRET_KEY defaults to ADMIN_API_KEY when not provided."""
        if not self.SECRET_KEY and self.ADMIN_API_KEY:
            object.__setattr__(self, "SECRET_KEY", self.ADMIN_API_KEY)
        return self

    def validate_runtime(self) -> None:
        """
        Additional runtime sanity checks not covered by Field validators.
        Raise ConfigurationError on invalid config.
        """
        if self.MAX_UPLOAD_MB <= 0:
            raise ConfigurationError("MAX_UPLOAD_MB", "must be > 0")
        if self.PREDICT_TIMEOUT_MS <= 0:
            raise ConfigurationError("PREDICT_TIMEOUT_MS", "must be > 0")
        if self.SESSION_TTL_H <= 0:
            raise ConfigurationError("SESSION_TTL_H", "must be > 0")
        if self.WORKERS <= 0:
            raise ConfigurationError("WORKERS", "must be > 0")
        self._ensure_predict_log_dir()

    def _ensure_predict_log_dir(self) -> None:
        """Create and validate the predict logging directory when enabled."""
        if not self.PREDICT_LOGGING_ENABLED:
            return

        raw_value = self.PREDICT_LOG_DIR
        try:
            path = Path(raw_value).expanduser()
        except Exception as exc:  # pragma: no cover - defensive path parsing
            self._disable_predict_logging("invalid_path", raw_value, exc)
            return

        try:
            path.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self._disable_predict_logging("create_failed", str(path), exc)
            return

        if not path.is_dir():
            self._disable_predict_logging("not_directory", str(path))
            return

        resolved = path.resolve()
        if not os.access(resolved, os.W_OK | os.X_OK):
            self._disable_predict_logging("not_writable", str(resolved))
            return

        object.__setattr__(self, "PREDICT_LOG_DIR", str(resolved))

    def _disable_predict_logging(self, reason: str, path_value: str, exc: Exception | None = None) -> None:
        """Disable predict logging and emit a structured warning."""
        object.__setattr__(self, "PREDICT_LOGGING_ENABLED", False)
        logger = logging.getLogger("PredictLogging")
        extra = {
            "event": "predict_logging_disabled",
            "reason": reason,
            "path": str(path_value),
        }
        if exc is not None:
            extra["error"] = repr(exc)
        logger.warning("predict_logging_disabled", extra=extra)

    def sanitized_dict(self, hide_keys: Iterable[str] | None = None) -> dict:
        """
        Return a dict of settings with secret-like keys masked.

        Default behavior:
        - Always mask ADMIN_API_KEY.
        - Mask any key containing KEY, SECRET, TOKEN, or PASSWORD.
        - For string secret values:
          - If length > 8: show first 2 and last 2 characters with middle replaced by stars
            e.g. "abxxxxyz" -> "ab****yz"
          - Otherwise: return "REDACTED"

        This method is intentionally lightweight and defensive (uses model_dump).
        """
        d = self.model_dump()
        hide_keys_set = {k.upper() for k in (hide_keys or []) if k}
        # Always hide ADMIN_API_KEY and any key matching secret-like substrings.
        hide_keys_set.add("ADMIN_API_KEY")
        # Collect keys from current dump that look secret-like
        for k in list(d.keys()):
            ku = k.upper()
            if any(p in ku for p in ("KEY", "SECRET", "TOKEN", "PASSWORD")):
                hide_keys_set.add(ku)

        def _mask_value(val: object) -> object:
            if not isinstance(val, str) or val == "":
                return "REDACTED"
            if len(val) > 8:
                # keep first 2 and last 2 chars, mask the rest
                return val[:2] + ("*" * (len(val) - 4)) + val[-2:]
            return "REDACTED"

        out: dict = {}
        for k, v in d.items():
            if k.upper() in hide_keys_set:
                try:
                    out[k] = _mask_value(v)
                except Exception:
                    # Defensive: sanitization should never raise, even for unexpected types
                    out[k] = "REDACTED"
            else:
                out[k] = v
        return out

    @property
    def as_dict(self) -> dict:
        """Backwards-compatible alias returning a sanitized dict for logging."""
        return self.sanitized_dict()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Construct Settings and run additional validations.

    This is cached to ensure a single settings instance across the process.
    """
    try:
        s = Settings()
        s.validate_runtime()
        return s
    except Exception as exc:
        # Raise RuntimeError to cause fail-fast behavior on startup
        raise RuntimeError(f"Configuration validation failed: {exc}") from exc


__all__ = ["ConfigurationError", "Settings", "get_settings"]
