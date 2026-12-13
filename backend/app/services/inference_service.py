"""Synchronous model preprocessing, forward pass, Platt/raw calibration, and Grad-CAM++."""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image

from backend.app.core.constants import DISPLAY_SIZE
from backend.app.services.image_validator import ValidatedImage
from backend.app.services.model_registry import ModelEntry
from ml.src.datasets.transforms import build_eval_transforms, preprocess_for_xrv
from ml.src.evaluation.calibration import apply_platt_scaling, sigmoid_np
from ml.src.models.registry_specs import TARGET_PATHOLOGIES
from ml.src.xai.gradcam import encode_rgba_png_base64, render_rgba_heatmap
from ml.src.xai.zone_extractor import extract_spatial_zones

_PREVIEW_LETTERBOX = A.Compose(
    [
        A.LongestMaxSize(max_size=DISPLAY_SIZE, interpolation=cv2.INTER_AREA),
        A.PadIfNeeded(
            min_height=DISPLAY_SIZE,
            min_width=DISPLAY_SIZE,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
        ),
    ]
)


@dataclass(frozen=True)
class AnalysisResult:
    """Outputs of a single synchronous model analysis run."""

    predictions: list[dict[str, Any]]
    heatmaps: dict[str, dict[str, Any]]
    display_preview_base64: str
    processed_dimensions: list[int]
    calibration_method: str
    threshold_strategy: str
    preprocessing_ms: float
    forward_pass_ms: float
    gradcam_ms: float


def _encode_gray_png_base64(gray_512: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(gray_512, mode="L").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_aligned_preview(gray_uint8: np.ndarray, *, source: str) -> str:
    """Build a 512x512 grayscale preview matching the model's exact spatial geometry."""
    if source == "torchxrayvision":
        h, w = gray_uint8.shape
        crop_side = min(h, w)
        top = (h - crop_side) // 2
        left = (w - crop_side) // 2
        cropped = gray_uint8[top : top + crop_side, left : left + crop_side]
        resized = cv2.resize(
            cropped, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_AREA
        )
        return _encode_gray_png_base64(resized)

    letterboxed = _PREVIEW_LETTERBOX(image=gray_uint8)["image"]
    return _encode_gray_png_base64(letterboxed)


def _confidence_tier(prob: float, threshold: float) -> str:
    if prob >= max(0.75, threshold):
        return "HIGH"
    if prob >= threshold:
        return "MODERATE"
    if prob >= max(0.0, threshold - 0.10):
        return "BORDERLINE"
    return "LOW"


def analyze_image(
    entry: ModelEntry,
    validated: ValidatedImage,
    *,
    explain_classes: str,
    colormap: str,
    device: torch.device,
) -> AnalysisResult:
    """Run preprocessing, forward inference, calibration, and Grad-CAM++ in worker thread."""
    if entry.model is None or entry.explainer is None:
        raise RuntimeError(f"ModelEntry '{entry.model_id}' is not loaded.")

    with entry.track_concurrency():
        # 1. Preprocessing + aligned preview
        t0 = time.perf_counter()
        target_h, target_w = entry.spec.input_size
        if entry.spec.source == "torchxrayvision":
            input_tensor = preprocess_for_xrv(
                validated.gray_uint8, image_size=target_h
            ).unsqueeze(0)
        else:
            rgb_stacked = np.stack([validated.gray_uint8] * 3, axis=-1)
            transform = build_eval_transforms(image_size=target_h, use_clahe=False)
            input_tensor = transform(image=rgb_stacked)["image"].unsqueeze(0)

        preview_uri = _build_aligned_preview(validated.gray_uint8, source=entry.spec.source)
        preprocessing_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Forward pass (raw logits, fp32) + calibration dispatch
        t1 = time.perf_counter()
        x_device = input_tensor.to(device)
        with torch.inference_mode():
            logits_np = entry.model(x_device).float().cpu().numpy()  # [1, 5]
        raw_logits = logits_np[0]

        cal_method = str(
            entry.calibration.get("calibration_method", entry.spec.calibration_method)
        )
        thr_strategy = str(
            entry.calibration.get("threshold_strategy", entry.spec.threshold_strategy)
        )

        if cal_method == "platt_scaling":
            platt_params = entry.calibration["platt_params"]
            cal_probs = apply_platt_scaling(logits_np, platt_params)[0]
            thresholds_map = entry.calibration["youden_thresholds"]
        elif cal_method == "none_raw_sigmoid":
            # xrv_densenet121_chex: pure sigmoid(raw_logits) + native op_threshs
            cal_probs = sigmoid_np(logits_np)[0]
            thresholds_map = entry.calibration["native_op_threshs"]
        else:
            raise ValueError(f"Unsupported calibration_method '{cal_method}'.")

        predictions: list[dict[str, Any]] = []
        prob_by_idx: list[tuple[int, float]] = []
        for idx, pathology in enumerate(TARGET_PATHOLOGIES):
            prob = float(cal_probs[idx])
            thr = float(thresholds_map.get(pathology, 0.5))
            logit = float(raw_logits[idx])
            is_pos = prob >= thr
            predictions.append(
                {
                    "pathology": pathology,
                    "raw_logit": round(logit, 4),
                    "calibrated_probability": round(prob, 4),
                    "threshold": round(thr, 4),
                    "is_positive": bool(is_pos),
                    "confidence_tier": _confidence_tier(prob, thr),
                }
            )
            prob_by_idx.append((idx, prob))

        # Sort predictions descending by calibrated probability.
        predictions.sort(key=lambda item: item["calibrated_probability"], reverse=True)
        forward_pass_ms = (time.perf_counter() - t1) * 1000.0

        # 3. Grad-CAM++ overlays + radiological zone extraction
        t2 = time.perf_counter()
        if explain_classes == "none":
            target_indices: list[int] = []
        elif explain_classes == "all":
            target_indices = list(range(len(TARGET_PATHOLOGIES)))
        else:
            # positive_or_top1
            pred_by_name = {p["pathology"]: p for p in predictions}
            target_indices = [
                idx
                for idx, name in enumerate(TARGET_PATHOLOGIES)
                if pred_by_name[name]["is_positive"]
            ]
            if not target_indices:
                top_idx = max(prob_by_idx, key=lambda pair: pair[1])[0]
                target_indices = [top_idx]

        heatmaps: dict[str, dict[str, Any]] = {}
        if target_indices:
            with torch.enable_grad():
                for class_idx in target_indices:
                    pathology = TARGET_PATHOLOGIES[class_idx]
                    x_grad = input_tensor.detach().clone().to(device)
                    cam_2d = entry.explainer.generate_cam(x_grad, class_idx)
                    zone_info = extract_spatial_zones(cam_2d)
                    rgba = render_rgba_heatmap(
                        cam_2d,
                        output_size=DISPLAY_SIZE,
                        colormap=colormap,
                    )
                    heatmaps[pathology] = {
                        "heatmap_rgba_base64": encode_rgba_png_base64(rgba),
                        "spatial_zones": zone_info["spatial_zones"],
                        "peak_activation_coords": zone_info["peak_activation_coords"],
                        "mean_activation": zone_info["mean_activation"],
                    }

        gradcam_ms = (time.perf_counter() - t2) * 1000.0

    return AnalysisResult(
        predictions=predictions,
        heatmaps=heatmaps,
        display_preview_base64=preview_uri,
        processed_dimensions=[target_w, target_h],
        calibration_method=cal_method,
        threshold_strategy=thr_strategy,
        preprocessing_ms=round(preprocessing_ms, 2),
        forward_pass_ms=round(forward_pass_ms, 2),
        gradcam_ms=round(gradcam_ms, 2),
    )
