"""Phase 0 environment, CUDA wheel, and reproducibility smoke tests."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch

from ml.src.utils.reproducibility import (
    DEFAULT_SEED,
    get_hardware_summary,
    resolve_device,
    seed_everything,
)


@pytest.mark.parametrize(
    "module_name",
    [
        "torch",
        "torchvision",
        "timm",
        "torchxrayvision",
        "pytorch_grad_cam",
        "albumentations",
        "cv2",
        "PIL",
        "sklearn",
        "scipy",
        "iterstrat",
        "mlflow",
        "fastapi",
        "pydantic",
        "httpx",
    ],
)
def test_core_dependencies_importable(module_name: str) -> None:
    """Verify all pinned ML, XAI, and FastAPI packages import cleanly."""
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_cuda_pytorch_and_albumentations_versions() -> None:
    """Confirm CUDA-enabled PyTorch wheel and exact Albumentations version are installed."""
    import albumentations

    assert "+cu" in torch.__version__, f"Expected CUDA PyTorch wheel, got {torch.__version__}"
    assert albumentations.__version__ == "2.0.8"


def test_seed_everything_reproducibility() -> None:
    """Confirm deterministic RNG generation across Python, NumPy, and PyTorch."""
    seed_everything(DEFAULT_SEED)
    t1 = torch.rand(4)
    a1 = np.random.rand(4)

    seed_everything(DEFAULT_SEED)
    t2 = torch.rand(4)
    a2 = np.random.rand(4)

    assert torch.equal(t1, t2)
    assert np.array_equal(a1, a2)


def test_cuda_rtx_hardware_and_bf16_support() -> None:
    """Confirm RTX GPU visibility, CUDA device resolution, and Ampere bfloat16 support."""
    summary = get_hardware_summary()
    assert summary["cuda_available"] is True
    assert summary["bf16_supported"] is True
    assert resolve_device("auto").type == "cuda"
    assert resolve_device("cpu").type == "cpu"
