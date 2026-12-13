"""Served model catalog endpoint."""

from fastapi import APIRouter, Request

from backend.app.core.constants import DISCLAIMER_PAYLOAD
from backend.app.schemas.models import ModelsResponse
from backend.app.services.model_registry import ModelRegistry

router = APIRouter()


@router.get("/models", response_model=ModelsResponse, tags=["Models"])
async def list_models(request: Request) -> ModelsResponse:
    """Return all registered MVP models, benchmark metrics, and calibration metadata."""
    registry: ModelRegistry = request.app.state.registry
    return ModelsResponse(
        models=registry.model_infos(),
        disclaimer=DISCLAIMER_PAYLOAD,
    )
