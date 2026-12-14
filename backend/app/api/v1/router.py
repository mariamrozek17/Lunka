"""API v1 router aggregator."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.v1 import analyze, health, models

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health.router)
api_v1_router.include_router(models.router)
api_v1_router.include_router(analyze.router)
