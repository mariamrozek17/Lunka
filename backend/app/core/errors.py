"""Structured API errors and FastAPI exception handlers preserving medical disclaimers."""

from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.core.constants import (
    DISCLAIMER_HEADER_NAME,
    DISCLAIMER_HEADER_VALUE,
    DISCLAIMER_PAYLOAD,
)

logger = logging.getLogger("lunka.errors")


class APIError(Exception):
    """Domain error mapped cleanly to the structured JSON ErrorResponse contract."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


def build_error_response(
    status_code: int,
    code: str,
    message: str,
    request_id: str | None = None,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    """Build a JSONResponse adhering to ErrorResponse and carrying X-Medical-Disclaimer."""
    req_id = request_id or f"req_{uuid4().hex[:12]}"
    payload: dict[str, Any] = {
        "error": {
            "code": code,
            "message": message,
            "request_id": req_id,
            "details": details,
        },
        "disclaimer": DISCLAIMER_PAYLOAD,
    }
    return JSONResponse(
        status_code=status_code,
        content=payload,
        headers={DISCLAIMER_HEADER_NAME: DISCLAIMER_HEADER_VALUE},
    )


def _request_id_from_request(request: Request) -> str:
    req_id = getattr(request.state, "request_id", None)
    if isinstance(req_id, str) and req_id:
        return req_id
    new_id = f"req_{uuid4().hex[:12]}"
    request.state.request_id = new_id
    return new_id


def register_exception_handlers(app: FastAPI) -> None:
    """Attach structured exception handlers to the FastAPI app."""

    @app.exception_handler(APIError)
    async def handle_api_error(request: Request, exc: APIError) -> JSONResponse:
        return build_error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            request_id=_request_id_from_request(request),
            details=exc.details,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        code_map = {
            404: "NOT_FOUND",
            405: "METHOD_NOT_ALLOWED",
        }
        return build_error_response(
            status_code=exc.status_code,
            code=code_map.get(exc.status_code, f"HTTP_{exc.status_code}"),
            message=str(exc.detail),
            request_id=_request_id_from_request(request),
            details=None,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return build_error_response(
            status_code=422,
            code="INVALID_REQUEST",
            message="Request validation failed.",
            request_id=_request_id_from_request(request),
            details={"errors": exc.errors()},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        req_id = _request_id_from_request(request)
        logger.exception("Unhandled error for request_id=%s", req_id, exc_info=exc)
        return build_error_response(
            status_code=500,
            code="INTERNAL_ERROR",
            message="An unexpected internal error occurred during request processing.",
            request_id=req_id,
            details=None,
        )
