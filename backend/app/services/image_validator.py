"""Pure-memory image signature validation, safe Pillow decoding, and OOD heuristics."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageOps

from backend.app.core.constants import (
    JPEG_MAGIC,
    LOW_RES_SIDE,
    MAX_IMAGE_PIXELS,
    MIN_IMAGE_SIDE,
    OOD_BORDER_FRACTION,
    OOD_MAX_ASPECT_RATIO,
    OOD_MAX_MEAN_CHANNEL_DIFF,
    OOD_MAX_MEAN_HSV_SATURATION,
    OOD_MAX_WHITE_BORDER_FRACTION,
    OOD_MIN_ASPECT_RATIO,
    OOD_MIN_SHANNON_ENTROPY_BITS,
    OOD_WHITE_PIXEL_THRESHOLD,
    PNG_MAGIC,
)
from backend.app.core.errors import APIError

# Enforce Pillow decompression-bomb limit globally on import.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


@dataclass(frozen=True)
class ValidatedImage:
    """In-memory decoded image ready for preprocessing and OOD inspection."""

    gray_uint8: np.ndarray
    rgb_uint8: np.ndarray | None
    detected_format: Literal["PNG", "JPEG"]
    width: int
    height: int
    quality_warnings: list[dict[str, str]]


def detect_format(data: bytes) -> Literal["PNG", "JPEG"]:
    """Identify image format strictly via file magic bytes (never trust filename/MIME)."""
    if data.startswith(PNG_MAGIC):
        return "PNG"
    if data.startswith(JPEG_MAGIC):
        return "JPEG"
    raise APIError(
        status_code=415,
        code="UNSUPPORTED_FORMAT",
        message="Uploaded file signature does not match a supported PNG or JPEG radiograph.",
        details={"supported_formats": ["PNG", "JPEG"]},
    )


def _scale_high_bit_depth_to_uint8(arr: np.ndarray) -> np.ndarray:
    arr_f = np.asarray(arr, dtype=np.float32)
    if arr_f.size == 0 or not np.isfinite(arr_f).all():
        raise APIError(
            status_code=400,
            code="CORRUPTED_IMAGE",
            message="Image contains non-finite or empty pixel values.",
        )
    lo = float(np.min(arr_f))
    hi = float(np.max(arr_f))
    if hi - lo <= 1e-6:
        return np.zeros(arr_f.shape, dtype=np.uint8)
    scaled = (arr_f - lo) / (hi - lo) * 255.0
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def _shannon_entropy_bits(gray_uint8: np.ndarray) -> float:
    hist = np.bincount(gray_uint8.ravel(), minlength=256).astype(np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return 0.0
    probs = hist[hist > 0.0] / total
    return float(-np.sum(probs * np.log2(probs)))


def compute_quality_warnings(
    gray_uint8: np.ndarray,
    rgb_uint8: np.ndarray | None,
    width: int,
    height: int,
) -> list[dict[str, str]]:
    """Compute non-blocking OOD and resolution quality warnings for an uploaded image."""
    warnings_list: list[dict[str, str]] = []

    # 1. Color photo check (radiographs should be achromatic)
    if rgb_uint8 is not None:
        hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV)
        mean_sat = float(np.mean(hsv[:, :, 1])) / 255.0
        rgb_i16 = rgb_uint8.astype(np.int16)
        channel_diff = np.max(rgb_i16, axis=2) - np.min(rgb_i16, axis=2)
        mean_diff = float(np.mean(channel_diff))
        if mean_sat > OOD_MAX_MEAN_HSV_SATURATION or mean_diff > OOD_MAX_MEAN_CHANNEL_DIFF:
            warnings_list.append(
                {
                    "code": "COLOR_IMAGE_DETECTED",
                    "severity": "warning",
                    "message": (
                        f"Uploaded image exhibits non-trivial color saturation "
                        f"(mean HSV saturation={mean_sat:.3f}, channel diff={mean_diff:.1f}). "
                        "Standard chest radiographs are grayscale; verify the uploaded file."
                    ),
                }
            )

    # 2. Structural / entropy / white-border OOD heuristics
    ood_reasons: list[str] = []
    aspect_ratio = float(width) / float(max(height, 1))
    if aspect_ratio < OOD_MIN_ASPECT_RATIO or aspect_ratio > OOD_MAX_ASPECT_RATIO:
        ood_reasons.append(
            f"unusual aspect ratio ({aspect_ratio:.2f}, expected "
            f"{OOD_MIN_ASPECT_RATIO:.2f}–{OOD_MAX_ASPECT_RATIO:.2f})"
        )

    entropy = _shannon_entropy_bits(gray_uint8)
    if entropy < OOD_MIN_SHANNON_ENTROPY_BITS:
        ood_reasons.append(f"low intensity entropy ({entropy:.2f} bits)")

    bw = max(1, int(round(width * OOD_BORDER_FRACTION)))
    bh = max(1, int(round(height * OOD_BORDER_FRACTION)))
    border_mask = np.zeros((height, width), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True
    border_pixels = gray_uint8[border_mask]
    white_frac = float(np.mean(border_pixels >= OOD_WHITE_PIXEL_THRESHOLD))
    if white_frac > OOD_MAX_WHITE_BORDER_FRACTION:
        ood_reasons.append(
            f"clipped white border ({white_frac:.1%} >= {OOD_WHITE_PIXEL_THRESHOLD})"
        )

    if ood_reasons:
        warnings_list.append(
            {
                "code": "SUSPECTED_NON_CXR_OOD",
                "severity": "warning",
                "message": (
                    "Image properties differ from typical chest radiographs ("
                    + "; ".join(ood_reasons)
                    + "). Predictions may be unreliable."
                ),
            }
        )

    # 3. Low resolution informational warning
    if min(width, height) < LOW_RES_SIDE:
        warnings_list.append(
            {
                "code": "LOW_RESOLUTION",
                "severity": "info",
                "message": (
                    f"Input resolution ({width}x{height}) has shorter side below "
                    f"{LOW_RES_SIDE}px; upscaling may blur subtle pulmonary markings."
                ),
            }
        )

    return warnings_list


def validate_and_decode(data: bytes, *, max_bytes: int) -> ValidatedImage:
    """Validate uploaded bytes in memory and decode grayscale/RGB arrays plus OOD warnings."""
    if len(data) > max_bytes:
        raise APIError(
            status_code=413,
            code="FILE_SIZE_EXCEEDED",
            message=f"Uploaded file exceeds the {max_bytes // (1024 * 1024)} MB size limit.",
            details={"max_bytes": max_bytes, "received_bytes": len(data)},
        )

    if not data:
        raise APIError(
            status_code=400,
            code="CORRUPTED_IMAGE",
            message="Uploaded file is empty.",
        )

    detected_format = detect_format(data)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as verify_img:
                verify_img.verify()

            with Image.open(io.BytesIO(data)) as raw_img:
                raw_img.load()
                img: Image.Image = ImageOps.exif_transpose(raw_img)
                width, height = img.size
                if width * height > MAX_IMAGE_PIXELS:
                    raise Image.DecompressionBombError(
                        f"Image pixels ({width * height}) exceed limit ({MAX_IMAGE_PIXELS})."
                    )
                if min(width, height) < MIN_IMAGE_SIDE:
                    raise APIError(
                        status_code=400,
                        code="IMAGE_TOO_SMALL",
                        message=(
                            f"Image dimensions ({width}x{height}) are below the minimum "
                            f"{MIN_IMAGE_SIDE}x{MIN_IMAGE_SIDE} px requirement."
                        ),
                        details={"width": width, "height": height, "min_side": MIN_IMAGE_SIDE},
                    )

                mode = img.mode
                rgb_uint8: np.ndarray | None = None
                if mode in {"I;16", "I;16B", "I;16L", "I;16N", "I", "F"}:
                    gray_uint8 = _scale_high_bit_depth_to_uint8(np.asarray(img))
                elif mode in {"L", "1"}:
                    gray_uint8 = np.asarray(img.convert("L"), dtype=np.uint8)
                else:
                    rgb_img = img.convert("RGB")
                    rgb_uint8 = np.asarray(rgb_img, dtype=np.uint8)
                    gray_uint8 = np.asarray(rgb_img.convert("L"), dtype=np.uint8)
    except APIError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise APIError(
            status_code=413,
            code="IMAGE_DIMENSIONS_EXCEEDED",
            message="Image pixel count exceeds safe processing limits (4096x4096).",
            details={"max_pixels": MAX_IMAGE_PIXELS},
        ) from exc
    except Exception as exc:
        raise APIError(
            status_code=400,
            code="CORRUPTED_IMAGE",
            message="Failed to decode image bytes; file appears corrupted or truncated.",
        ) from exc

    if gray_uint8.ndim != 2 or gray_uint8.size == 0 or not np.isfinite(gray_uint8).all():
        raise APIError(
            status_code=400,
            code="CORRUPTED_IMAGE",
            message="Decoded image array is empty or invalid.",
        )

    quality_warnings = compute_quality_warnings(gray_uint8, rgb_uint8, width, height)
    return ValidatedImage(
        gray_uint8=gray_uint8,
        rgb_uint8=rgb_uint8,
        detected_format=detected_format,
        width=width,
        height=height,
        quality_warnings=quality_warnings,
    )
