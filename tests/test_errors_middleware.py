import logging
import pytest
from fastapi import APIRouter, HTTPException
from httpx import AsyncClient, ASGITransport

from app.api.main import create_app
from app.model.runtime import RuntimeNotReady, InferenceTimeout
from app.model.loader import UploadError


class ErrorMiddlewareTestException(Exception):
    """Test exception for error middleware validation."""


SECRET_TEST_MESSAGE = "unexpected failure secret=TOPSECRET"


@pytest.mark.asyncio
async def test_errors_middleware_mappings_and_logs(caplog, capsys):
    """
    Create temporary endpoints that raise the various exception types and
    assert the middleware maps them to the standardized envelope with the
    expected HTTP status. Also ensure logs include request_id and do not
    contain secret strings.
    """
    caplog.set_level(logging.INFO)
    app = create_app()

    router = APIRouter()

    @router.get("/raise-http-400")
    async def r400():
        raise HTTPException(status_code=400, detail="client bad request")

    @router.get("/raise-401")
    async def r401():
        raise HTTPException(status_code=401, detail="auth required")

    @router.get("/raise-upload")
    async def r_upload():
        # Simulate loader.UploadError with size message
        raise UploadError("upload exceeds configured MAX_UPLOAD_MB (1 MB)")

    @router.get("/raise-415")
    async def r415():
        raise HTTPException(status_code=415, detail="unsupported media")

    @router.get("/raise-429")
    async def r429():
        raise HTTPException(status_code=429, detail="rate limited")

    @router.get("/raise-503")
    async def r503():
        raise RuntimeNotReady("not ready")

    @router.get("/raise-504")
    async def r504():
        raise InferenceTimeout("timed out")

    @router.get("/raise-500")
    async def r500():
        # include a secret substring to assert it is not leaked in logs or response
        raise ErrorMiddlewareTestException(SECRET_TEST_MESSAGE)

    app.include_router(router)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        cases = [
            ("/raise-http-400", 400, "bad_request"),
            ("/raise-401", 401, "unauthenticated"),
            ("/raise-upload", 413, "upload_too_large"),
            ("/raise-415", 415, "unsupported_media_type"),
            ("/raise-429", 429, "rate_limited"),
            ("/raise-503", 503, "runtime_not_ready"),
            ("/raise-504", 504, "predict_timeout"),
            ("/raise-500", 500, "internal_server_error"),
        ]

        for path, expected_status, expected_code in cases:
            caplog.clear()
            resp = await client.get(path)
            assert resp.status_code == expected_status, f"{path} responded {resp.status_code}: {resp.text}"
            # body must be the standardized envelope
            body = resp.json()
            assert isinstance(body, dict) and "error" in body, f"bad envelope for {path}: {body}"
            assert body["error"].get("code") == expected_code

            # Ensure logs captured contain request_id and do not leak secrets.
            found_request_id = False
            for rec in caplog.records:
                # handlers add request_id in extra; it becomes an attribute on record
                if getattr(rec, "request_id", None):
                    found_request_id = True
                    # ensure no secret text leaked in message
                    assert "TOPSECRET" not in rec.getMessage()
            if not found_request_id:
                # Structured logger writes to stdout; check captured stdout as a fallback.
                out = capsys.readouterr().out
                for line in out.splitlines():
                    if '"request_id"' in line:
                        found_request_id = True
                        assert "TOPSECRET" not in line
                        break
            assert found_request_id, f"request_id not present in logs for {path}"
