from fastapi.testclient import TestClient
import pytest

from app.api.main import create_app
from app.core.settings import Settings

ORIGIN_ALLOWED = "https://allowed.example"
ORIGIN_BLOCKED = "https://evil.example"
ORIGIN_OTHER = "http://example.com"


def _client_with_settings(settings: Settings) -> TestClient:
    app = create_app(settings)
    return TestClient(app)


def test_allowed_preflight_returns_cors_headers():
    s = Settings()
    s.ALLOWED_ORIGINS = [ORIGIN_ALLOWED]
    s.ALLOW_CORS_CREDENTIALS = False

    client = _client_with_settings(s)
    headers = {"Origin": ORIGIN_ALLOWED, "Access-Control-Request-Method": "GET"}
    r = client.options("/health", headers=headers)

    # Preflight should include Access-Control-Allow-Origin and methods
    assert r.status_code in (200, 204, 400)
    assert "access-control-allow-origin" in r.headers
    assert r.headers["access-control-allow-origin"] == ORIGIN_ALLOWED
    assert "access-control-allow-methods" in r.headers
    assert "GET" in r.headers["access-control-allow-methods"]


def test_blocked_origin_returns_no_cors_headers():
    s = Settings()
    s.ALLOWED_ORIGINS = [ORIGIN_ALLOWED]
    s.ALLOW_CORS_CREDENTIALS = False

    client = _client_with_settings(s)
    headers = {"Origin": ORIGIN_BLOCKED, "Access-Control-Request-Method": "GET"}
    r = client.options("/health", headers=headers)

    # Origin not in allowed list -> no CORS response headers should be present
    assert r.status_code in (200, 204, 400)
    assert "access-control-allow-origin" not in r.headers
    assert "access-control-allow-credentials" not in r.headers


def test_allow_credentials_reflected_when_enabled():
    s = Settings()
    s.ALLOWED_ORIGINS = [ORIGIN_ALLOWED]
    s.ALLOW_CORS_CREDENTIALS = True

    client = _client_with_settings(s)
    # Actual request (non-preflight)
    r = client.get("/health", headers={"Origin": ORIGIN_ALLOWED})

    assert r.status_code == 200 or r.status_code == 503 or r.status_code == 200
    assert "access-control-allow-origin" in r.headers
    assert r.headers["access-control-allow-origin"] == ORIGIN_ALLOWED
    # The middleware should reflect the allow_credentials flag
    assert r.headers.get("access-control-allow-credentials") == "true"


def test_wildcard_plus_credentials_is_disabled_and_safe():
    s = Settings()
    s.ALLOWED_ORIGINS = ["*"]
    s.ALLOW_CORS_CREDENTIALS = True  # insecure in combination with wildcard; app should disable credentials

    client = _client_with_settings(s)
    r = client.get("/health", headers={"Origin": ORIGIN_OTHER})

    # Credentials must be disabled by the app when wildcard origins + credentials requested.
    assert "access-control-allow-credentials" not in r.headers
    # When wildcard origins are configured and credentials disabled, middleware should return '*' as allow-origin.
    assert r.headers.get("access-control-allow-origin") == "*"
