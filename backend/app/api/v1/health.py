"""Liveness and readiness health endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.app.core.constants import SERVICE_VERSION
from backend.app.schemas.models import HealthResponse
from backend.app.services.model_registry import ModelRegistry

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def get_health(request: Request) -> HealthResponse:
    """Return service health, compute device, loaded models, and uptime."""
    registry: ModelRegistry = request.app.state.registry
    return HealthResponse(**registry.health_info(SERVICE_VERSION))
