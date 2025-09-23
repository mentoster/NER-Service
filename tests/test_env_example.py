# Test that .env.example is parsable and sensitive values are redacted by Settings.sanitized_dict
from dotenv import dotenv_values
from pathlib import Path
from app.core.settings import Settings


def test_env_example_parsable_and_redacted():
    env_path = Path(__file__).resolve().parents[1] / ".env.example"
    parsed = dotenv_values(str(env_path))
    # required keys that must appear in the example file
    required_keys = {
        "PORT",
        "WORKERS",
        "ADMIN_API_KEY",
        "SESSION_TTL_H",
        "ALLOWED_ORIGINS",
        "MODEL_STORAGE_PATH",
        "DEFAULT_MODEL_ID",
        "MODEL_BACKEND",
        "MAX_INPUT_LEN",
        "PREDICT_TIMEOUT_MS",
        "MAX_UPLOAD_MB",
        "LOG_LEVEL",
        "ENABLE_PROMETHEUS",
        "ENABLE_OPENAPI_UI",
    }

    # Ensure all required keys are present in the parsed .env.example (value may be empty string)
    missing = [k for k in required_keys if k not in parsed]
    assert not missing, f"Missing keys in .env.example: {missing}"

    # Instantiate Settings from parsed values (Pydantic will coerce types)
    # Filter out explicit None entries from dotenv_values (it may use None for absent keys)
    init_kwargs = {k: v for k, v in parsed.items() if v is not None}
    settings = Settings(**init_kwargs)

    # Ensure sanitized_dict exists and masks admin key
    sd = settings.sanitized_dict()
    assert "ADMIN_API_KEY" in sd

    raw_admin = parsed.get("ADMIN_API_KEY")
    masked = sd.get("ADMIN_API_KEY")
    # Masked value must not equal the raw value and should either contain masking characters or be 'REDACTED'
    assert masked != raw_admin, "ADMIN_API_KEY must be masked by sanitized_dict()"
    assert masked == "REDACTED" or ("*" in str(masked)), "Masked ADMIN_API_KEY must show redaction"
