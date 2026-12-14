"""Tests for POST /api/v1/analyze validation, error contracts, OOD heuristics & calibration."""

from __future__ import annotations

import base64
import io
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.constants import (
    DISCLAIMER_HEADER_NAME,
    DISCLAIMER_HEADER_VALUE,
    LIMITATIONS_NOTICE,
    PNG_MAGIC,
)
from backend.app.schemas.analyze import AnalyzeResponse
from backend.app.schemas.common import ErrorResponse
from backend.app.services.image_validator import compute_quality_warnings
from tests.backend.conftest import (
    make_color_png,
    make_cxr_like_jpeg,
    make_cxr_like_png,
    make_solid_png,
)


def _decode_data_uri(uri: str) -> Image.Image:
    assert uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    return Image.open(io.BytesIO(raw))


def test_analyze_happy_path_png_and_jpeg(client: TestClient) -> None:
    png_bytes = make_cxr_like_png()
    resp = client.post(
        "/api/v1/analyze",
        files={"file": ("cxr.png", png_bytes, "image/png")},
        data={"model_id": "swin_tiny_chexpert"},
    )
    assert resp.status_code == 200
    assert resp.headers.get(DISCLAIMER_HEADER_NAME) == DISCLAIMER_HEADER_VALUE

    parsed = AnalyzeResponse.model_validate(resp.json())
    assert parsed.input_metadata.detected_format == "PNG"
    assert parsed.input_metadata.processed_dimensions == [224, 224]
    assert parsed.quality_warnings == []
    assert len(parsed.predictions) == 5

    probs = [p.calibrated_probability for p in parsed.predictions]
    assert probs == sorted(probs, reverse=True)
    assert len(parsed.explainability.heatmaps) >= 1

    first_hm = next(iter(parsed.explainability.heatmaps.values()))
    hm_img = _decode_data_uri(first_hm.heatmap_rgba_base64)
    assert hm_img.mode == "RGBA"
    assert hm_img.size == (512, 512)

    preview_img = _decode_data_uri(parsed.input_metadata.display_preview_base64)
    assert preview_img.size == (512, 512)

    assert parsed.description.generator_mode == "template"
    assert parsed.description.limitations_notice == LIMITATIONS_NOTICE
    assert parsed.disclaimer.regulatory_classification == "RESEARCH_AND_EDUCATIONAL_ONLY"

    # JPEG upload (even with mismatched .png filename, magic bytes take precedence)
    jpg_bytes = make_cxr_like_jpeg()
    resp_jpg = client.post(
        "/api/v1/analyze",
        files={"file": ("misleading.png", jpg_bytes, "image/png")},
        data={"model_id": "densenet121_chexpert"},
    )
    assert resp_jpg.status_code == 200
    assert resp_jpg.json()["input_metadata"]["detected_format"] == "JPEG"


def test_analyze_explain_classes_modes_and_xrv_calibration(client: TestClient) -> None:
    png_bytes = make_cxr_like_png()

    resp_all = client.post(
        "/api/v1/analyze",
        files={"file": ("cxr.png", png_bytes, "image/png")},
        data={"model_id": "densenet121_chexpert", "explain_classes": "all", "colormap": "turbo"},
    )
    assert resp_all.status_code == 200
    parsed_all = AnalyzeResponse.model_validate(resp_all.json())
    assert len(parsed_all.explainability.heatmaps) == 5
    assert parsed_all.explainability.colormap == "turbo"

    resp_none = client.post(
        "/api/v1/analyze",
        files={"file": ("cxr.png", png_bytes, "image/png")},
        data={"model_id": "densenet121_chexpert", "explain_classes": "none"},
    )
    assert resp_none.status_code == 200
    assert len(resp_none.json()["explainability"]["heatmaps"]) == 0

    # TorchXRayVision reference uses raw sigmoid and injected native_op_threshs (0.3)
    resp_xrv = client.post(
        "/api/v1/analyze",
        files={"file": ("cxr.png", png_bytes, "image/png")},
        data={"model_id": "xrv_densenet121_chex"},
    )
    assert resp_xrv.status_code == 200
    parsed_xrv = AnalyzeResponse.model_validate(resp_xrv.json())
    assert parsed_xrv.inference_metadata.calibration_method == "none_raw_sigmoid"
    assert parsed_xrv.inference_metadata.threshold_strategy == "xrv_native_op_threshs"
    for pred in parsed_xrv.predictions:
        assert pred.threshold == pytest.approx(0.3)
        expected_prob = 1.0 / (1.0 + math.exp(-pred.raw_logit))
        assert pred.calibrated_probability == pytest.approx(expected_prob, abs=5e-4)


def test_analyze_error_contracts_and_disclaimer_preservation(client: TestClient) -> None:
    def _assert_error(resp, expected_status: int, expected_code: str) -> None:
        assert resp.status_code == expected_status
        assert resp.headers.get(DISCLAIMER_HEADER_NAME) == DISCLAIMER_HEADER_VALUE
        parsed = ErrorResponse.model_validate(resp.json())
        assert parsed.error.code == expected_code
        assert parsed.disclaimer.regulatory_classification == "RESEARCH_AND_EDUCATIONAL_ONLY"

    # 1. PDF bytes -> 415 UNSUPPORTED_FORMAT
    _assert_error(
        client.post(
            "/api/v1/analyze",
            files={"file": ("doc.pdf", b"%PDF-1.4 fake pdf", "application/pdf")},
        ),
        415,
        "UNSUPPORTED_FORMAT",
    )

    # 2. PNG magic + garbage -> 400 CORRUPTED_IMAGE
    _assert_error(
        client.post(
            "/api/v1/analyze",
            files={"file": ("broken.png", PNG_MAGIC + b"not-a-valid-ihdr-chunk", "image/png")},
        ),
        400,
        "CORRUPTED_IMAGE",
    )

    # 3. Too small (32x32) -> 400 IMAGE_TOO_SMALL
    small_buf = io.BytesIO()
    Image.new("L", (32, 32), color=120).save(small_buf, format="PNG")
    _assert_error(
        client.post(
            "/api/v1/analyze",
            files={"file": ("tiny.png", small_buf.getvalue(), "image/png")},
        ),
        400,
        "IMAGE_TOO_SMALL",
    )

    # 3b. Pixel count > MAX_IMAGE_PIXELS (5000x5000 = 25M > 16.77M) -> 413 IMAGE_DIMENSIONS_EXCEEDED
    bomb_buf = io.BytesIO()
    Image.new("L", (5000, 5000), color=0).save(bomb_buf, format="PNG", compress_level=9)
    _assert_error(
        client.post(
            "/api/v1/analyze",
            files={"file": ("bomb.png", bomb_buf.getvalue(), "image/png")},
        ),
        413,
        "IMAGE_DIMENSIONS_EXCEEDED",
    )

    # 4. > 15 MB stream -> 413 FILE_SIZE_EXCEEDED
    oversized_15mb = PNG_MAGIC + (b"\x00" * (15 * 1024 * 1024))
    _assert_error(
        client.post(
            "/api/v1/analyze",
            files={"file": ("huge.png", oversized_15mb, "image/png")},
        ),
        413,
        "FILE_SIZE_EXCEEDED",
    )

    # 5. > 16 MiB Content-Length middleware check -> 413 FILE_SIZE_EXCEEDED
    oversized_17mb = PNG_MAGIC + (b"\x00" * (17 * 1024 * 1024))
    _assert_error(
        client.post(
            "/api/v1/analyze",
            files={"file": ("huge17.png", oversized_17mb, "image/png")},
        ),
        413,
        "FILE_SIZE_EXCEEDED",
    )

    png_bytes = make_cxr_like_png()

    # 6. Unknown model_id -> 422 UNKNOWN_MODEL_ID
    _assert_error(
        client.post(
            "/api/v1/analyze",
            files={"file": ("cxr.png", png_bytes, "image/png")},
            data={"model_id": "convnext_tiny_chexpert"},
        ),
        422,
        "UNKNOWN_MODEL_ID",
    )

    # 7. hybrid_llm deferred -> 422 INVALID_PARAMETER
    _assert_error(
        client.post(
            "/api/v1/analyze",
            files={"file": ("cxr.png", png_bytes, "image/png")},
            data={"description_mode": "hybrid_llm"},
        ),
        422,
        "INVALID_PARAMETER",
    )

    # 8. Bad colormap -> 422 INVALID_PARAMETER
    _assert_error(
        client.post(
            "/api/v1/analyze",
            files={"file": ("cxr.png", png_bytes, "image/png")},
            data={"colormap": "viridis"},
        ),
        422,
        "INVALID_PARAMETER",
    )

    # 9. Missing file field -> 422 INVALID_REQUEST
    _assert_error(
        client.post("/api/v1/analyze", data={"model_id": "swin_tiny_chexpert"}),
        422,
        "INVALID_REQUEST",
    )


    # 10. Empty 0-byte file -> 400 CORRUPTED_IMAGE
    _assert_error(
        client.post(
            "/api/v1/analyze",
            files={"file": ("empty.png", b"", "image/png")},
        ),
        400,
        "CORRUPTED_IMAGE",
    )


def test_analyze_rgba_and_16bit_grayscale_png_inputs(client: TestClient) -> None:
    # Achromatic RGBA PNG with alpha channel should decode cleanly without OOD color false positive.
    gray = np.linspace(20, 210, 256 * 256, dtype=np.uint8).reshape(256, 256)
    rgba = np.dstack([gray, gray, gray, np.full_like(gray, 255)])
    rgba_buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(rgba_buf, format="PNG")

    resp_rgba = client.post(
        "/api/v1/analyze",
        files={"file": ("rgba_cxr.png", rgba_buf.getvalue(), "image/png")},
        data={"model_id": "swin_tiny_chexpert", "explain_classes": "none"},
    )
    assert resp_rgba.status_code == 200
    assert resp_rgba.json()["quality_warnings"] == []

    # 16-bit grayscale PNG ('I;16') should rescale cleanly to uint8.
    arr_16 = (gray.astype(np.uint16)) * 256
    i16_buf = io.BytesIO()
    Image.fromarray(arr_16).save(i16_buf, format="PNG")
    resp_16 = client.post(
        "/api/v1/analyze",
        files={"file": ("cxr_16bit.png", i16_buf.getvalue(), "image/png")},
        data={"model_id": "densenet121_chexpert", "explain_classes": "none"},
    )
    assert resp_16.status_code == 200
    assert resp_16.json()["input_metadata"]["detected_format"] == "PNG"


def test_analyze_non_blocking_ood_and_resolution_warnings(client: TestClient) -> None:
    # Color image warning
    resp_color = client.post(
        "/api/v1/analyze",
        files={"file": ("color.png", make_color_png(), "image/png")},
        data={"explain_classes": "none"},
    )
    assert resp_color.status_code == 200
    codes_color = {w["code"] for w in resp_color.json()["quality_warnings"]}
    assert "COLOR_IMAGE_DETECTED" in codes_color

    # Extreme aspect ratio warning (1000x300)
    wide_png = make_cxr_like_png(width=1000, height=300)
    resp_wide = client.post(
        "/api/v1/analyze",
        files={"file": ("wide.png", wide_png, "image/png")},
        data={"explain_classes": "none"},
    )
    assert resp_wide.status_code == 200
    codes_wide = {w["code"] for w in resp_wide.json()["quality_warnings"]}
    assert "SUSPECTED_NON_CXR_OOD" in codes_wide

    # Low resolution warning (150x150)
    low_png = make_cxr_like_png(width=150, height=150)
    resp_low = client.post(
        "/api/v1/analyze",
        files={"file": ("low.png", low_png, "image/png")},
        data={"explain_classes": "none"},
    )
    assert resp_low.status_code == 200
    codes_low = {w["code"] for w in resp_low.json()["quality_warnings"]}
    assert "LOW_RESOLUTION" in codes_low

    # Solid white image triggers low entropy + white border
    solid_png = make_solid_png()
    resp_solid = client.post(
        "/api/v1/analyze",
        files={"file": ("solid.png", solid_png, "image/png")},
        data={"explain_classes": "none"},
    )
    assert resp_solid.status_code == 200
    codes_solid = {w["code"] for w in resp_solid.json()["quality_warnings"]}
    assert "SUSPECTED_NON_CXR_OOD" in codes_solid

    # Direct unit test on compute_quality_warnings
    gray_clean = np.linspace(0, 220, 256 * 256, dtype=np.uint8).reshape(256, 256)
    assert compute_quality_warnings(gray_clean, None, 256, 256) == []
