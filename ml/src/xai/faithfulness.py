"""Quantitative XAI faithfulness (Insertion/Deletion AUC) and Adebayo sanity checks."""

from __future__ import annotations

import copy
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim

from ml.src.models.factory import get_classifier_parameters
from ml.src.xai.gradcam import GradCAMPlusPlusExplainer, get_gradcam_target_layers


def _blur_baseline_tensor(input_tensor: torch.Tensor) -> torch.Tensor:
    """Create a Gaussian-blurred counterfactual baseline matching input_tensor shape."""
    arr = input_tensor[0].detach().cpu().numpy()  # [C, H, W]
    blurred_channels = [
        cv2.GaussianBlur(arr[c], ksize=(21, 21), sigmaX=7.0, sigmaY=7.0)
        for c in range(arr.shape[0])
    ]
    blurred = np.stack(blurred_channels, axis=0)[None, ...]
    return torch.from_numpy(blurred).to(device=input_tensor.device, dtype=input_tensor.dtype)


def _reset_module_parameters(module: nn.Module, generator: torch.Generator) -> None:
    for param in module.parameters():
        if param.ndim >= 2:
            nn.init.normal_(param, mean=0.0, std=0.05, generator=generator)
        else:
            nn.init.zeros_(param)


@torch.inference_mode()
def compute_insertion_deletion_auc(
    model: nn.Module,
    input_tensor: torch.Tensor,
    cam_map: np.ndarray,
    class_idx: int,
    *,
    steps: int = 20,
    device: torch.device | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Insertion & Deletion AUC curves vs. a seeded random-order baseline."""
    model.eval()
    target_device = device or next(model.parameters()).device
    x = input_tensor.to(target_device)
    baseline = _blur_baseline_tensor(x)

    _, _, height, width = x.shape
    cam = cv2.resize(
        np.asarray(cam_map, dtype=np.float32),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    n_pixels = height * width
    cam_order = np.argsort(-cam.reshape(-1), kind="stable")
    rng = np.random.default_rng(seed)
    random_order = rng.permutation(n_pixels)

    fractions = np.linspace(0.0, 1.0, steps + 1)

    def _run_curves(order: np.ndarray) -> tuple[list[float], list[float]]:
        ins_probs: list[float] = []
        del_probs: list[float] = []
        for frac in fractions:
            k = int(round(float(frac) * n_pixels))
            mask_flat = np.zeros(n_pixels, dtype=np.float32)
            if k > 0:
                mask_flat[order[:k]] = 1.0
            mask_t = torch.from_numpy(mask_flat.reshape(1, 1, height, width)).to(
                device=target_device, dtype=x.dtype
            )

            x_ins = baseline * (1.0 - mask_t) + x * mask_t
            x_del = x * (1.0 - mask_t) + baseline * mask_t

            p_ins = float(torch.sigmoid(model(x_ins))[0, class_idx].item())
            p_del = float(torch.sigmoid(model(x_del))[0, class_idx].item())
            ins_probs.append(p_ins)
            del_probs.append(p_del)
        return ins_probs, del_probs

    ins_cam, del_cam = _run_curves(cam_order)
    ins_rand, del_rand = _run_curves(random_order)

    return {
        "insertion_auc": float(np.trapezoid(ins_cam, fractions)),
        "deletion_auc": float(np.trapezoid(del_cam, fractions)),
        "random_insertion_auc": float(np.trapezoid(ins_rand, fractions)),
        "random_deletion_auc": float(np.trapezoid(del_rand, fractions)),
        "insertion_curve": ins_cam,
        "deletion_curve": del_cam,
    }


def run_adebayo_randomization_check(
    model: nn.Module,
    model_id: str,
    input_tensor: torch.Tensor,
    class_idx: int,
    *,
    device: torch.device | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Run cascading weight-randomization sanity check (Adebayo et al., 2018)."""
    target_device = device or next(model.parameters()).device
    x = input_tensor.to(target_device)

    orig_explainer = GradCAMPlusPlusExplainer(model, model_id)
    cam_orig = orig_explainer.generate_cam(x, class_idx)

    # Stage 1: randomize classification head only.
    model_head_rand = copy.deepcopy(model).to(target_device)
    gen = torch.Generator(device=target_device).manual_seed(seed)
    with torch.no_grad():
        for param in get_classifier_parameters(model_head_rand):
            if param.ndim >= 2:
                nn.init.normal_(param, mean=0.0, std=0.05, generator=gen)
            else:
                nn.init.zeros_(param)

    cam_head = GradCAMPlusPlusExplainer(model_head_rand, model_id).generate_cam(x, class_idx)

    # Stage 2: randomize classification head + target representation block.
    model_block_rand = copy.deepcopy(model_head_rand).to(target_device)
    target_layers, _ = get_gradcam_target_layers(model_block_rand, model_id)
    with torch.no_grad():
        for layer in target_layers:
            _reset_module_parameters(layer, gen)

    cam_block = GradCAMPlusPlusExplainer(model_block_rand, model_id).generate_cam(x, class_idx)

    def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
        corr = spearmanr(a.ravel(), b.ravel()).statistic
        return 0.0 if np.isnan(corr) else float(corr)

    return {
        "ssim_head_randomized": float(ssim(cam_orig, cam_head, data_range=1.0)),
        "ssim_block_randomized": float(ssim(cam_orig, cam_block, data_range=1.0)),
        "spearman_head_randomized": _safe_spearman(cam_orig, cam_head),
        "spearman_block_randomized": _safe_spearman(cam_orig, cam_block),
    }
