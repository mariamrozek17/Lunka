"""Chest X-ray analysis endpoint (POST /api/v1/analyze)."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, File, Form, Request, UploadFile

from backend.app.core.config import Settings
from backend.app.core.constants import (
    COLORMAPS,
    DISCLAIMER_PAYLOAD,
    DISPLAY_SIZE,
    EXPLAIN_MODES,
    SERVICE_VERSION,
)
from backend.app.core.errors import APIError
from backend.app.schemas.analyze import AnalyzeResponse
from backend.app.services.description_service import get_description_generator
from backend.app.services.image_validator import validate_and_decode
from backend.app.services.inference_service import analyze_image
from backend.app.services.model_registry import ModelRegistry

router = APIRouter()

_READ_CHUNK_BYTES = 1024 * 1024  # 1 MiB chunks


@router.post("/analyze", response_model=AnalyzeResponse, tags=["Inference"])
async def post_analyze(
    request: Request,
    file: UploadFile = File(...),
    model_id: str | None = Form(None),
    explain_classes: str = Form("positive_or_top1"),
    colormap: str = Form("inferno"),
    description_mode: str = Form("template"),
) -> AnalyzeResponse:
    """Run multi-label classification, Grad-CAM++ overlays, and XAI description on an X-ray."""
    request_id = f"req_{uuid4().hex[:12]}"
    request.state.request_id = request_id

    settings: Settings = request.app.state.settings
    registry: ModelRegistry = request.app.state.registry
    selected_model_id = model_id or settings.default_model_id

    if explain_classes not in EXPLAIN_MODES:
        raise APIError(
            status_code=422,
            code="INVALID_PARAMETER",
            message=f"Unsupported explain_classes '{explain_classes}'.",
            details={"supported_explain_classes": list(EXPLAIN_MODES)},
        )
    if colormap not in COLORMAPS:
        raise APIError(
            status_code=422,
            code="INVALID_PARAMETER",
            message=f"Unsupported colormap '{colormap}'.",
            details={"supported_colormaps": list(COLORMAPS)},
        )
    generator = get_description_generator(description_mode)
    entry = registry.get_entry(selected_model_id)

    # Read uploaded bytes strictly in memory with early abort over max_upload_bytes.
    max_bytes = settings.max_upload_bytes
    chunks: list[bytes] = []
    total_read = 0
    try:
        while True:
            chunk = await file.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > max_bytes:
                raise APIError(
                    status_code=413,
                    code="FILE_SIZE_EXCEEDED",
                    message=(
                        f"Uploaded file exceeds the {settings.max_upload_mb} MB size limit."
                    ),
                    details={"max_bytes": max_bytes},
                )
            chunks.append(chunk)
    finally:
        await file.close()

    raw_bytes = b"".join(chunks)
    del chunks

    validated = validate_and_decode(raw_bytes, max_bytes=max_bytes)
    del raw_bytes

    result = await registry.run_locked(
        entry,
        analyze_image,
        validated,
        explain_classes=explain_classes,
        colormap=colormap,
        device=registry.device,
        timeout=settings.inference_timeout_seconds,
    )

    t_desc = time.perf_counter()
    description = generator.generate(
        model_display_name=entry.spec.display_name,
        model_family=entry.spec.family,
        predictions=result.predictions,
        heatmaps=result.heatmaps,
    )
    description_ms = (time.perf_counter() - t_desc) * 1000.0

    total_latency_ms = round(
        result.preprocessing_ms
        + result.forward_pass_ms
        + result.gradcam_ms
        + description_ms,
        2,
    )

    aspect_ratio = round(float(validated.width) / float(max(validated.height, 1)), 4)
    device_str = "cuda:0" if registry.device.type == "cuda" else "cpu"

    response = AnalyzeResponse(
        request_id=request_id,
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        model_used={
            "model_id": entry.model_id,
            "display_name": entry.spec.display_name,
            "family": entry.spec.family,
            "version": SERVICE_VERSION,
        },
        input_metadata={
            "filename": file.filename or "upload",
            "detected_format": validated.detected_format,
            "original_dimensions": [validated.width, validated.height],
            "processed_dimensions": result.processed_dimensions,
            "display_preview_base64": result.display_preview_base64,
            "aspect_ratio": aspect_ratio,
        },
        quality_warnings=validated.quality_warnings,
        predictions=result.predictions,
        explainability={
            "method": "GradCAMPlusPlus",
            "colormap": colormap,
            "overlay_resolution": [DISPLAY_SIZE, DISPLAY_SIZE],
            "heatmaps": result.heatmaps,
        },
        description=description,
        inference_metadata={
            "device": device_str,
            "calibration_method": result.calibration_method,
            "threshold_strategy": result.threshold_strategy,
            "explain_classes": explain_classes,
            "total_latency_ms": total_latency_ms,
            "preprocessing_ms": result.preprocessing_ms,
            "forward_pass_ms": result.forward_pass_ms,
            "gradcam_ms": result.gradcam_ms,
            "description_ms": round(description_ms, 2),
        },
        disclaimer=DISCLAIMER_PAYLOAD,
    )
    del validated
    return response
