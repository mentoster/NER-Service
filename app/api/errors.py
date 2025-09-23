"""Error envelope helpers used by route handlers and exception mapping."""

from __future__ import annotations

from typing import Dict

from fastapi import HTTPException
from fastapi.responses import JSONResponse

from app.api import schemas


def make_error(code: str, message: str) -> Dict[str, Dict[str, str]]:
    """
    Build the standardized error envelope.

    Returns:
        {"error": {"code": str, "message": str}}
    """
    return {"error": {"code": code, "message": message}}


def error_response(code: str, message: str, status_code: int):
    """
    Build a FastAPI JSONResponse containing the standardized envelope.

    This helper is useful for exception handlers that want to return a response
    without raising an HTTPException.
    """
    body = make_error(code, message)
    return JSONResponse(status_code=status_code, content=body)


def raise_http_error(status_code: int, code: str, message: str) -> None:
    """
    Raise an HTTPException carrying the error envelope in `detail`.

    Note: FastAPI's default exception handler will place this object under `detail`.
    An application-level exception mapper/middleware can convert `detail`
    into a response body exactly matching the envelope if required.
    """
    detail = make_error(code, message)
    raise HTTPException(status_code=status_code, detail=detail)


__all__ = ["make_error", "raise_http_error", "error_response"]
