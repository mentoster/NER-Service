from __future__ import annotations

import time

from fastapi.testclient import TestClient
import pytest

from app.api.main import create_app
from app.core.settings import Settings
from app.api import auth as auth_mod


def _make_settings():
    s = Settings()
    s.ADMIN_API_KEY = "test_admin_key_12345"
    s.SECRET_KEY = "test_secret_key_67890"
    s.SESSION_TTL_H = 1
    s.RATE_LIMIT_LOGIN_PER_MIN = 2
    s.ENABLE_PROMETHEUS = True
    return s


def test_valid_login_sets_cookie():
    settings = _make_settings()
    app = create_app(settings)
    client = TestClient(app)
    # ensure fresh limiter
    auth_mod._limiter = auth_mod.LoginRateLimiter(limit_per_min=settings.RATE_LIMIT_LOGIN_PER_MIN)
    resp = client.post("/api/admin/login", json={"api_key": settings.ADMIN_API_KEY})
    assert resp.status_code == 200
    assert resp.json().get("ok") is True
    assert client.cookies.get(auth_mod.COOKIE_NAME) is not None


def test_invalid_login_returns_401_and_rate_limited_after_N():
    settings = _make_settings()
    app = create_app(settings)
    client = TestClient(app)
    auth_mod._limiter = auth_mod.LoginRateLimiter(limit_per_min=2)
    r1 = client.post("/api/admin/login", json={"api_key": "bad"})
    assert r1.status_code == 401
    r2 = client.post("/api/admin/login", json={"api_key": "bad"})
    assert r2.status_code == 401
    r3 = client.post("/api/admin/login", json={"api_key": "bad"})
    assert r3.status_code == 429


def test_header_api_key_auth_allowed():
    settings = _make_settings()
    app = create_app(settings)
    client = TestClient(app)
    r = client.get("/api/admin/metrics", headers={"x-api-key": settings.ADMIN_API_KEY})
    assert r.status_code == 200


def test_logout_clears_cookie():
    settings = _make_settings()
    app = create_app(settings)
    client = TestClient(app)
    auth_mod._limiter = auth_mod.LoginRateLimiter(limit_per_min=settings.RATE_LIMIT_LOGIN_PER_MIN)
    client.post("/api/admin/login", json={"api_key": settings.ADMIN_API_KEY})
    assert client.cookies.get(auth_mod.COOKIE_NAME)
    r2 = client.post("/api/admin/logout")
    assert r2.status_code == 200
    assert client.cookies.get(auth_mod.COOKIE_NAME) is None


def test_session_expiry_rejected(monkeypatch):
    settings = _make_settings()
    app = create_app(settings)
    client = TestClient(app)
    auth_mod._limiter = auth_mod.LoginRateLimiter(limit_per_min=settings.RATE_LIMIT_LOGIN_PER_MIN)
    now = auth_mod.time.time()
    r = client.post("/api/admin/login", json={"api_key": settings.ADMIN_API_KEY})
    assert r.status_code == 200
    token = client.cookies.get(auth_mod.COOKIE_NAME)
    assert token
    # advance time beyond expiry so validation fails
    future = now + settings.SESSION_TTL_H * 3600 + 10
    monkeypatch.setattr(auth_mod.time, "time", lambda: future)
    r2 = client.get("/api/admin/metrics")
    assert r2.status_code == 401
