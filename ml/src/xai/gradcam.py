"""Grad-CAM++ explainability engine for CNN (DenseNet-121) and Swin-Tiny ViT models."""

from __future__ import annotations

import base64
import io
from typing import Callable

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

SUPPORTED_COLORMAPS: tuple[str, ...] = ("inferno", "turbo", "jet")


def swin_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    """Convert timm Swin block activations (4D BHWC in timm>=1.0 or 3D BLC) to BCHW."""
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2).contiguous()
    if tensor.ndim == 3:
        batch_size, num_tokens, channels = tensor.shape
        side = int(num_tokens**0.5)
        if side * side != num_tokens:
            raise ValueError(f"Expected square token grid, got {num_tokens} tokens.")
        return tensor.reshape(batch_size, side, side, channels).permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Unsupported Swin activation ndim={tensor.ndim}")


def get_gradcam_target_layers(
    model: nn.Module,
    model_id: str,
) -> tuple[list[nn.Module], Callable[[torch.Tensor], torch.Tensor] | None]:
    """Resolve architecture-safe Grad-CAM++ target layers and optional reshape transform."""
    base = model.backbone if hasattr(model, "backbone") else model

    if model_id in {"densenet121_chexpert", "xrv_densenet121_chex", "xrv_densenet121_mimic"}:
        # Target denseblock4.denselayer16 instead of features.norm5 to avoid DenseNet's
        # subsequent inplace ReLU backward-hook RuntimeError.
        return [base.features.denseblock4.denselayer16], None

    if model_id == "swin_tiny_chexpert":
        return [base.layers[-1].blocks[-1].norm1], swin_reshape_transform

    raise ValueError(f"Unsupported model_id '{model_id}' for Grad-CAM++ target resolution.")


class GradCAMPlusPlusExplainer:
    """Thread-unsafe wrapper around pytorch-grad-cam GradCAMPlusPlus; synchronize externally."""

    def __init__(self, model: nn.Module, model_id: str) -> None:
        self.model = model
        self.model_id = model_id
        self.target_layers, self.reshape_transform = get_gradcam_target_layers(model, model_id)
        self._cam = GradCAMPlusPlus(
            model=self.model,
            target_layers=self.target_layers,
            reshape_transform=self.reshape_transform,
        )

    def generate_cam(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Compute normalized [H, W] float32 Grad-CAM++ activation map in [0.0, 1.0]."""
        self.model.eval()
        targets = [ClassifierOutputTarget(int(class_idx))]
        grayscale_cam = self._cam(input_tensor=input_tensor, targets=targets)
        cam_2d = np.asarray(grayscale_cam[0], dtype=np.float32)
        cam_2d = np.nan_to_num(cam_2d, nan=0.0, posinf=1.0, neginf=0.0)
        cam_2d = np.maximum(cam_2d, 0.0)
        max_val = float(cam_2d.max())
        if max_val > 1e-8:
            cam_2d = cam_2d / max_val
        return np.clip(cam_2d, 0.0, 1.0).astype(np.float32)


def render_rgba_heatmap(
    cam_norm: np.ndarray,
    *,
    output_size: int = 512,
    colormap: str = "inferno",
    alpha_threshold: float = 0.15,
    max_alpha: int = 235,
) -> np.ndarray:
    """Upsample a normalized [0, 1] CAM to 512x512 and encode as transparent uint8 RGBA."""
    if colormap not in SUPPORTED_COLORMAPS:
        raise ValueError(
            f"Unsupported colormap '{colormap}'. Expected one of {SUPPORTED_COLORMAPS}."
        )

    cam_f = np.clip(np.asarray(cam_norm, dtype=np.float32), 0.0, 1.0)
    resized = cv2.resize(
        cam_f,
        (output_size, output_size),
        interpolation=cv2.INTER_CUBIC,
    )
    resized = np.clip(resized, 0.0, 1.0)

    cmap = matplotlib.colormaps[colormap]
    rgb_float = cmap(resized)[..., :3]
    rgb_uint8 = np.clip(np.round(rgb_float * 255.0), 0, 255).astype(np.uint8)

    alpha = np.zeros((output_size, output_size), dtype=np.uint8)
    active = resized >= alpha_threshold
    if np.any(active):
        denom = max(1.0 - alpha_threshold, 1e-6)
        scaled = (resized[active] - alpha_threshold) / denom
        alpha[active] = np.clip(np.round(scaled * float(max_alpha)), 0, max_alpha).astype(np.uint8)

    return np.dstack([rgb_uint8, alpha])


def encode_rgba_png_base64(rgba: np.ndarray) -> str:
    """Encode an RGBA uint8 array as a base64 PNG data URI."""
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
