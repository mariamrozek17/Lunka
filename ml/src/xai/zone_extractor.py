"""Radiological 6+1 anatomical zone extraction from normalized Grad-CAM++ maps."""

from __future__ import annotations

from typing import Any

import numpy as np

# Standard radiological viewing orientation: viewer-left = patient anatomical Right.
# Coordinates are (x_min, x_max, y_min, y_max) normalized in [0.0, 1.0].
RADIOLOGICAL_ZONES: dict[str, tuple[float, float, float, float]] = {
    "Right Upper Zone": (0.00, 0.40, 0.00, 0.33),
    "Right Mid Zone": (0.00, 0.40, 0.33, 0.67),
    "Right Lower Zone": (0.00, 0.40, 0.67, 1.00),
    "Left Upper Zone": (0.60, 1.00, 0.00, 0.33),
    "Left Mid Zone": (0.60, 1.00, 0.33, 0.67),
    "Left Lower Zone": (0.60, 1.00, 0.67, 1.00),
    "Central / Cardiomediastinal Zone": (0.35, 0.65, 0.30, 0.85),
}


def extract_spatial_zones(
    cam_norm: np.ndarray,
    *,
    activation_threshold: float = 0.45,
    top_k_fallback: int = 2,
) -> dict[str, Any]:
    """Extract active radiological zones and peak coordinates from a [0, 1] CAM map."""
    cam = np.clip(np.asarray(cam_norm, dtype=np.float32), 0.0, 1.0)
    if cam.ndim != 2:
        raise ValueError(f"Expected 2D CAM array, got shape {cam.shape}")

    height, width = cam.shape
    zone_scores: dict[str, float] = {}

    for zone_name, (x0, x1, y0, y1) in RADIOLOGICAL_ZONES.items():
        c_start = max(0, int(round(x0 * width)))
        c_end = min(width, max(c_start + 1, int(round(x1 * width))))
        r_start = max(0, int(round(y0 * height)))
        r_end = min(height, max(r_start + 1, int(round(y1 * height))))
        patch = cam[r_start:r_end, c_start:c_end]
        zone_scores[zone_name] = float(np.mean(patch)) if patch.size > 0 else 0.0

    sorted_zones = sorted(zone_scores.items(), key=lambda kv: kv[1], reverse=True)
    active_zones = [name for name, score in sorted_zones if score >= activation_threshold]

    if not active_zones and float(cam.max()) > 1e-6:
        active_zones = [name for name, score in sorted_zones[:top_k_fallback] if score > 0.0]

    peak_flat = int(np.argmax(cam))
    peak_y_idx, peak_x_idx = divmod(peak_flat, width)
    peak_x = round((float(peak_x_idx) + 0.5) / float(width), 4)
    peak_y = round((float(peak_y_idx) + 0.5) / float(height), 4)

    return {
        "spatial_zones": active_zones,
        "peak_activation_coords": [peak_x, peak_y],
        "mean_activation": round(float(np.mean(cam)), 4),
        "zone_scores": {k: round(v, 4) for k, v in zone_scores.items()},
    }
