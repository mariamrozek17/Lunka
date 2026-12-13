"""Shared fixtures and synthetic image helpers for FastAPI backend tests."""

from __future__ import annotations

import io
from collections.abc import Iterator

import numpy as np
import pytest
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.services.model_registry import ModelRegistry
from ml.src.models.factory import build_model
from ml.src.models.registry_specs import TARGET_PATHOLOGIES


def make_cxr_like_png(width: int = 320, height: int = 390, seed: int = 42) -> bytes:
    """Create an in-memory grayscale PNG with radiograph-like entropy and zero OOD flags."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy = width * 0.5, height * 0.5
    radial = np.exp(-(((xx - cx) / (width * 0.35)) ** 2 + ((yy - cy) / (height * 0.35)) ** 2))
    grad = 25.0 + 170.0 * radial + 20.0 * (yy / float(max(height, 1)))
    noise = rng.normal(0.0, 18.0, size=(height, width))
    arr = np.clip(np.round(grad + noise), 0, 230).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def make_cxr_like_jpeg(width: int = 320, height: int = 390, seed: int = 42) -> bytes:
    """Create an in-memory grayscale JPEG with radiograph-like entropy."""
    png_bytes = make_cxr_like_png(width=width, height=height, seed=seed)
    with Image.open(io.BytesIO(png_bytes)) as img:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        return buf.getvalue()


def make_color_png(width: int = 256, height: int = 256, seed: int = 99) -> bytes:
    """Create an in-memory saturated RGB PNG to trigger COLOR_IMAGE_DETECTED."""
    rng = np.random.default_rng(seed)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = rng.integers(160, 255, size=(height, width), dtype=np.uint8)
    arr[:, :, 1] = rng.integers(0, 60, size=(height, width), dtype=np.uint8)
    arr[:, :, 2] = rng.integers(0, 60, size=(height, width), dtype=np.uint8)

    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def make_solid_png(width: int = 256, height: int = 256, value: int = 255) -> bytes:
    """Create a flat PNG with zero entropy (triggers SUSPECTED_NON_CXR_OOD)."""
    arr = np.full((height, width), value, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def cached_mock_models() -> dict[str, tuple[nn.Module, dict[str, object]]]:
    """Build lightweight pretrained=False MVP models once per test session."""
    identity_platt = {p: {"a": 1.0, "b": 0.0} for p in TARGET_PATHOLOGIES}
    youden_half = {p: 0.5 for p in TARGET_PATHOLOGIES}
    custom_cal: dict[str, object] = {
        "calibration_method": "platt_scaling",
        "threshold_strategy": "youden_j",
        "platt_params": identity_platt,
        "youden_thresholds": youden_half,
    }
    xrv_cal: dict[str, object] = {
        "calibration_method": "none_raw_sigmoid",
        "threshold_strategy": "xrv_native_op_threshs",
        "platt_params": None,
        "native_op_threshs": {p: 0.3 for p in TARGET_PATHOLOGIES},
    }
    return {
        "densenet121_chexpert": (
            build_model("densenet121_chexpert", pretrained=False),
            custom_cal,
        ),
        "swin_tiny_chexpert": (
            build_model("swin_tiny_chexpert", pretrained=False),
            custom_cal,
        ),
        "xrv_densenet121_chex": (
            build_model("xrv_densenet121_chex", pretrained=False),
            xrv_cal,
        ),
    }


@pytest.fixture()
def mock_benchmark_payload() -> dict[str, object]:
    return {
        "internal_test": {
            "models": {
                "densenet121_chexpert": {"macro_auroc": 0.8173},
                "swin_tiny_chexpert": {"macro_auroc": 0.8229},
            }
        },
        "gold_test_valid": {
            "models": {
                "densenet121_chexpert": {"macro_auroc": 0.8750},
                "swin_tiny_chexpert": {"macro_auroc": 0.8724},
                "xrv_densenet121_chex": {"macro_auroc": 0.8283},
            }
        },
    }


@pytest.fixture()
def build_mock_app(
    cached_mock_models: dict[str, tuple[nn.Module, dict[str, object]]],
    mock_benchmark_payload: dict[str, object],
):
    """Return a factory creating fresh FastAPI apps backed by cached mock models."""

    def _factory(settings: Settings | None = None):
        effective_settings = settings or Settings(device="cpu")

        def _reg_factory(_s: Settings) -> ModelRegistry:
            return ModelRegistry.from_models(
                cached_mock_models,
                device="cpu",
                benchmark=mock_benchmark_payload,
                max_workers=effective_settings.executor_max_workers,
            )

        return create_app(settings=effective_settings, registry_factory=_reg_factory)

    return _factory


@pytest.fixture()
def client(build_mock_app) -> Iterator[TestClient]:
    app = build_mock_app()
    with TestClient(app) as test_client:
        yield test_client
