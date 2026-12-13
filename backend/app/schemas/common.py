"""Shared Pydantic v2 schemas: disclaimers, errors, and quality/OOD warnings."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel


class Disclaimer(BaseModel):
    """Mandatory regulatory disclaimer embedded in API responses."""

    regulatory_classification: str
    title: str
    message: str


class ErrorBody(BaseModel):
    """Structured error payload."""

    code: str
    message: str
    request_id: str
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    """Standardized API error response envelope."""

    error: ErrorBody
    disclaimer: Disclaimer


class QualityWarning(BaseModel):
    """Non-blocking image quality or out-of-distribution warning."""

    code: str
    severity: Literal["info", "warning"]
    message: str
