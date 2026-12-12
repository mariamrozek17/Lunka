"""Reproducibility and compute-environment diagnostics for the Lunka ML pipeline."""

from __future__ import annotations

import os
import platform
import random
from typing import Any

import numpy as np
import torch

DEFAULT_SEED: int = 42


def seed_everything(seed: int = DEFAULT_SEED, deterministic: bool = True) -> int:
    """Lock Python, NumPy, and PyTorch/CUDA RNG seeds for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    return seed


def resolve_device(preferred: str = "auto") -> torch.device:
    """Resolve the PyTorch compute device from 'auto', 'cuda', or 'cpu'."""
    normalized = preferred.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Requested CUDA device, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError(
        f"Unsupported device specifier '{preferred}'. Expected 'auto', 'cuda', or 'cpu'."
    )


def get_hardware_summary() -> dict[str, Any]:
    """Return host CPU, Python, PyTorch, and CUDA device capabilities."""
    cuda_available = torch.cuda.is_available()
    gpu_name: str | None = None
    gpu_vram_mb: int | None = None
    bf16_supported = False

    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_vram_mb = int(props.total_memory // (1024 * 1024))
        bf16_supported = bool(torch.cuda.is_bf16_supported())

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "gpu_vram_mb": gpu_vram_mb,
        "bf16_supported": bf16_supported,
    }
