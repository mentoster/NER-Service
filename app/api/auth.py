from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

from fastapi import Request, Response

from app.api.errors import raise_http_error
from app.core.metrics import inc_error
from app.core.settings import get_settings
from app.api import schemas

# Prefer itsdangerous for robust URL-safe signing, fallback to HMAC+base64.
try:
    from itsdangerous import URLSafeSerializer, BadSignature
    _HAS_ITS_DANGEROUS = True
except Exception:
    URLSafeSerializer = None  # type: ignore
    BadSignature = Exception  # type: ignore
    _HAS_ITS_DANGEROUS = False

COOKIE_NAME = "admin_session"


@dataclass
class AdminPrincipal:
    role: str = "admin"


def _get_signer(secret: str):
    if _HAS_ITS_DANGEROUS and URLSafeSerializer is not None:
        return URLSafeSerializer(secret)
    # else fallback: return secret string and use manual hmac methods
    return secret


def _sign_payload(payload: Dict, settings=None) -> str:
    """
    Sign the given payload using SECRET_KEY or ADMIN_API_KEY from the provided
    Settings instance. If settings is None, fall back to global get_settings().
    """
    if settings is None:
        settings = get_settings()
    secret = getattr(settings, "SECRET_KEY", None) or getattr(settings, "ADMIN_API_KEY", None) or ""
    if not secret:
        # No secret configured: treat as unreachable secure operation
        raise RuntimeError("No SECRET_KEY or ADMIN_API_KEY configured for signing")
    signer = _get_signer(secret)
    if _HAS_ITS_DANGEROUS and isinstance(signer, URLSafeSerializer):
        return signer.dumps(payload)
    # fallback: JSON + HMAC-SHA256 base64
    payload_b = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), payload_b, hashlib.sha256).digest()
    token = base64.urlsafe_b64encode(payload_b).decode("utf-8") + "." + base64.urlsafe_b64encode(sig).decode("utf-8")
    return token


def _unsign_payload(token: str, settings=None) -> Optional[Dict]:
    """
    Verify and extract the signed payload using SECRET_KEY or ADMIN_API_KEY from
    the provided Settings instance. If settings is None, fall back to get_settings().
    """
    if settings is None:
        settings = get_settings()
    secret = getattr(settings, "SECRET_KEY", None) or getattr(settings, "ADMIN_API_KEY", None) or ""
    if not secret:
        return None
    signer = _get_signer(secret)
    if _HAS_ITS_DANGEROUS and isinstance(signer, URLSafeSerializer):
        try:
            return signer.loads(token)
        except BadSignature:
            return None
    # fallback
    try:
        parts = token.split(".")
        if len(parts) != 2:
            return None
        payload_b = base64.urlsafe_b64decode(parts[0].encode("utf-8"))
        sig = base64.urlsafe_b64decode(parts[1].encode("utf-8"))
        expected = hmac.new(secret.encode("utf-8"), payload_b, hashlib.sha256).digest()
        if not hmac.compare_digest(expected, sig):
            return None
        return json.loads(payload_b.decode("utf-8"))
    except Exception:
        return None


def create_session_cookie(response: Response, principal: AdminPrincipal, settings=None) -> None:
    """
    Issue a signed session cookie for the given principal.
    """
    if settings is None:
        settings = get_settings()
    exp = int(time.time() + int(settings.SESSION_TTL_H) * 3600)
    payload = {"role": principal.role, "exp": exp}
    token = _sign_payload(payload, settings=settings)
    # Set cookie attributes: HttpOnly, Secure, SameSite=Lax, Path="/", Max-Age
    secure_flag = getattr(settings, "COOKIE_SECURE", True)
    max_age = int(settings.SESSION_TTL_H) * 3600
    response.set_cookie(
        COOKIE_NAME,
        token,
        httponly=True,
        secure=secure_flag,
        samesite="lax",
        path="/",
        max_age=max_age,
    )


def clear_session_cookie(response: Response) -> None:
    """
    Clear session cookie (instruct browser to delete).
    """
    response.delete_cookie(COOKIE_NAME, path="/")


def validate_session_cookie(request: Request) -> Optional[AdminPrincipal]:
    """
    Validate signed session cookie and expiration. Returns AdminPrincipal or None.
    """
    try:
        token = request.cookies.get(COOKIE_NAME)
        if not token:
            return None
        # Prefer Settings instance from FastAPI app if available so validation uses the same secret.
        app = getattr(request, "app", None)
        settings = getattr(app.state if app else None, "settings", None) or get_settings()
        payload = _unsign_payload(token, settings=settings)
        if not payload:
            # signature invalid or unknown secret
            return None
        exp = int(payload.get("exp", 0))
        if time.time() > exp:
            # expired
            return None
        # ensure role matches expected
        role = payload.get("role")
        if role != "admin":
            return None
        return AdminPrincipal(role="admin")
    except Exception:
        return None


class LoginRateLimiter:
    """
    Simple in-memory IP -> deque(timestamp) rate limiter.

    Usage:
        allow = limiter.allow(ip)  # returns True if allowed, False if rate-limited
    """

    def __init__(self, limit_per_min: int = 5, window_s: int = 60):
        self.limit = int(limit_per_min)
        self.window = int(window_s)
        self.store: Dict[str, Deque[float]] = {}
        self.lock = threading.Lock()

    def allow(self, ip: str) -> bool:
        now = time.time()
        with self.lock:
            dq = self.store.get(ip)
            if dq is None:
                dq = deque()
                self.store[ip] = dq
            # purge old timestamps
            while dq and dq[0] <= now - self.window:
                dq.popleft()
            if len(dq) >= self.limit:
                # rate limited
                return False
            dq.append(now)
            return True

    def reset(self, ip: Optional[str] = None) -> None:
        with self.lock:
            if ip is None:
                self.store.clear()
            else:
                self.store.pop(ip, None)


def _get_limiter() -> LoginRateLimiter:
    try:
        settings_obj = get_settings()
        return LoginRateLimiter(limit_per_min=getattr(settings_obj, "RATE_LIMIT_LOGIN_PER_MIN", 5))
    except Exception:
        return LoginRateLimiter(limit_per_min=5)


_limiter = _get_limiter()


async def require_admin(request: Request) -> AdminPrincipal:
    """
    FastAPI dependency to require admin authentication.

    Accepts either a valid session cookie or the X-API-Key header matching ADMIN_API_KEY.
    Raises 401/403 via raise_http_error on failure.
    """
    # Prefer Settings instance from the FastAPI app when available (create_app sets app.state.settings).
    app = getattr(request, "app", None)
    settings = getattr(app.state if app else None, "settings", None) or get_settings()
    # First check header
    header_key = request.headers.get("x-api-key")
    if header_key and settings.ADMIN_API_KEY and header_key == settings.ADMIN_API_KEY:
        return AdminPrincipal()
    # Next check cookie session
    principal = validate_session_cookie(request)
    if principal:
        return principal
    # unauthenticated
    try:
        inc_error("auth")
    except Exception:
        pass
    raise_http_error(401, "unauthenticated", "authentication required")


__all__ = [
    "AdminPrincipal",
    "COOKIE_NAME",
    "LoginRateLimiter",
    "clear_session_cookie",
    "create_session_cookie",
    "require_admin",
    "validate_session_cookie",
]
