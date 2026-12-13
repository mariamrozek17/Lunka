"""Pydantic v2 schemas for POST /api/v1/analyze."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from backend.app.schemas.common import Disclaimer, QualityWarning


class ModelUsed(BaseModel):
    """Model metadata used for the analysis request."""

    model_id: str
    display_name: str
    family: str
    version: str


class InputMetadata(BaseModel):
    """Decoded input image properties and aligned 512x512 grayscale preview URI."""

    filename: str
    detected_format: Literal["PNG", "JPEG"]
    original_dimensions: list[int]
    processed_dimensions: list[int]
    display_preview_base64: str
    aspect_ratio: float


class Prediction(BaseModel):
    """Calibrated multi-label prediction for a single pathology."""

    pathology: str
    raw_logit: float
    calibrated_probability: float
    threshold: float
    is_positive: bool
    confidence_tier: Literal["HIGH", "MODERATE", "BORDERLINE", "LOW"]


class HeatmapEntry(BaseModel):
    """Grad-CAM++ transparent RGBA overlay and extracted radiological zones."""

    heatmap_rgba_base64: str
    spatial_zones: list[str]
    peak_activation_coords: list[float]
    mean_activation: float


class Explainability(BaseModel):
    """Grad-CAM++ explainability payload."""

    method: Literal["GradCAMPlusPlus"] = "GradCAMPlusPlus"
    colormap: str
    overlay_resolution: list[int]
    heatmaps: dict[str, HeatmapEntry]


class Description(BaseModel):
    """Structured XAI-grounded clinical-style description."""

    generator_mode: str
    summary: str
    findings: list[str]
    impression: str
    limitations_notice: str


class InferenceMetadata(BaseModel):
    """Stage-by-stage timing and calibration provenance for the request."""

    device: str
    calibration_method: str
    threshold_strategy: str
    explain_classes: str
    total_latency_ms: float
    preprocessing_ms: float
    forward_pass_ms: float
    gradcam_ms: float
    description_ms: float


class AnalyzeResponse(BaseModel):
    """Complete response payload for POST /api/v1/analyze."""

    request_id: str
    timestamp_utc: str
    model_used: ModelUsed
    input_metadata: InputMetadata
    quality_warnings: list[QualityWarning]
    predictions: list[Prediction]
    explainability: Explainability
    description: Description
    inference_metadata: InferenceMetadata
    disclaimer: Disclaimer
