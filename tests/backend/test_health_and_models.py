"""Tests for GET /api/v1/health, GET /api/v1/models, headers, and route boundaries."""

from __future__ import annotations

import starlette.formparsers as formparsers
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.constants import DISCLAIMER_HEADER_NAME, DISCLAIMER_HEADER_VALUE
from backend.app.schemas.common import ErrorResponse
from backend.app.schemas.models import HealthResponse, ModelsResponse


def test_health_endpoint_and_disclaimer_header(client: TestClient) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.headers.get(DISCLAIMER_HEADER_NAME) == DISCLAIMER_HEADER_VALUE

    parsed = HealthResponse.model_validate(resp.json())
    assert parsed.status == "healthy"
    assert parsed.loaded_models == [
        "densenet121_chexpert",
        "swin_tiny_chexpert",
    ]


def test_models_endpoint_contracts(client: TestClient) -> None:
    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    assert resp.headers.get(DISCLAIMER_HEADER_NAME) == DISCLAIMER_HEADER_VALUE

    parsed = ModelsResponse.model_validate(resp.json())
    assert parsed.disclaimer.regulatory_classification == "RESEARCH_AND_EDUCATIONAL_ONLY"
    assert len(parsed.models) == 2

    by_id = {m.model_id: m for m in parsed.models}
    assert "xrv_densenet121_chex" not in by_id
    assert by_id["densenet121_chexpert"].calibration_method == "platt_scaling"
    assert by_id["densenet121_chexpert"].threshold_strategy == "youden_j"
    assert by_id["swin_tiny_chexpert"].calibration_method == "platt_scaling"
    assert by_id["swin_tiny_chexpert"].threshold_strategy == "youden_j"
    assert by_id["swin_tiny_chexpert"].benchmark_metrics.gold_test_macro_auroc == 0.8724


def test_multipart_spool_limit_in_memory_privacy_and_routes(client: TestClient) -> None:
    settings = Settings()
    assert formparsers.MultiPartParser.spool_max_size >= settings.max_upload_bytes + 1024 * 1024

    # Unknown route under /api/v1 still receives the disclaimer header + ErrorResponse JSON.
    missing = client.get("/api/v1/does-not-exist")
    assert missing.status_code == 404
    assert missing.headers.get(DISCLAIMER_HEADER_NAME) == DISCLAIMER_HEADER_VALUE
    missing_err = ErrorResponse.model_validate(missing.json())
    assert missing_err.error.code == "NOT_FOUND"
    assert missing_err.disclaimer.regulatory_classification == "RESEARCH_AND_EDUCATIONAL_ONLY"

    # Unimplemented /compare route must return 404 with disclaimer headers.
    compare = client.post("/api/v1/compare")
    assert compare.status_code == 404
    ErrorResponse.model_validate(compare.json())
