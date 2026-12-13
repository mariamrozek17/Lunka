"""Pydantic v2 schemas for GET /api/v1/health and GET /api/v1/models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from backend.app.schemas.common import Disclaimer


class HealthResponse(BaseModel):
    """Service liveness, compute device, and loaded model status."""

    status: Literal["healthy", "degraded"]
    service_version: str
    device: str
    gpu_name: str | None = None
    loaded_models: list[str]
    uptime_seconds: float


class BenchmarkMetrics(BaseModel):
    """Frozen evaluation benchmark Macro AUROCs for model comparison."""

    gold_test_macro_auroc: float | None = None
    internal_test_macro_auroc: float | None = None


class ModelInfo(BaseModel):
    """Metadata and calibration strategy for a served chest X-ray model."""

    model_id: str
    display_name: str
    family: str
    architecture: str
    input_size: list[int]
    is_reference: bool
    is_loaded: bool
    target_pathologies: list[str]
    benchmark_metrics: BenchmarkMetrics
    calibration_method: str
    threshold_strategy: str


class ModelsResponse(BaseModel):
    """Response payload for GET /api/v1/models."""

    models: list[ModelInfo]
    disclaimer: Disclaimer
