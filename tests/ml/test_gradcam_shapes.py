"""Unit tests for Grad-CAM++ target layers, Swin BHWC/BLC reshape, RGBA PNGs, zones & XAI audits."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
import torch
from PIL import Image

from ml.src.models.factory import XRVLogitAdapter, build_model
from ml.src.xai.faithfulness import (
    compute_insertion_deletion_auc,
    run_adebayo_randomization_check,
)
from ml.src.xai.gradcam import (
    SUPPORTED_COLORMAPS,
    GradCAMPlusPlusExplainer,
    encode_rgba_png_base64,
    render_rgba_heatmap,
    swin_reshape_transform,
)
from ml.src.xai.zone_extractor import extract_spatial_zones


def test_swin_reshape_transform_bhwc_and_blc() -> None:
    bhwc = torch.randn(2, 7, 7, 768)
    out_4d = swin_reshape_transform(bhwc)
    assert out_4d.shape == (2, 768, 7, 7)

    blc = torch.randn(2, 49, 768)
    out_3d = swin_reshape_transform(blc)
    assert out_3d.shape == (2, 768, 7, 7)

    with pytest.raises(ValueError, match="square token grid"):
        swin_reshape_transform(torch.randn(1, 50, 768))

    with pytest.raises(ValueError, match="Unsupported Swin activation"):
        swin_reshape_transform(torch.randn(1, 768))


@pytest.mark.parametrize(
    ("model_id", "input_shape"),
    [
        ("densenet121_chexpert", (1, 3, 224, 224)),
        ("swin_tiny_chexpert", (1, 3, 224, 224)),
        ("xrv_densenet121_chex", (1, 1, 224, 224)),
    ],
)
def test_gradcam_plusplus_valid_maps_for_all_mvp_models(
    model_id: str,
    input_shape: tuple[int, int, int, int],
) -> None:
    model = build_model(model_id, pretrained=False).eval()
    if isinstance(model, XRVLogitAdapter):
        assert model.backbone.op_threshs is None
        assert model.backbone.apply_sigmoid is False

    explainer = GradCAMPlusPlusExplainer(model, model_id)
    x = torch.randn(*input_shape)
    cam = explainer.generate_cam(x, class_idx=0)

    assert cam.shape == (224, 224)
    assert cam.dtype == np.float32
    assert np.isfinite(cam).all()
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0 + 1e-6


@pytest.mark.parametrize("colormap", SUPPORTED_COLORMAPS)
def test_render_rgba_heatmap_and_base64_roundtrip(colormap: str) -> None:
    cam = np.zeros((224, 224), dtype=np.float32)
    cam[120:180, 40:90] = 0.85
    cam[10:20, 10:20] = 0.05  # Below 0.15 noise floor

    rgba = render_rgba_heatmap(
        cam, output_size=512, colormap=colormap, alpha_threshold=0.15, max_alpha=235
    )
    assert rgba.shape == (512, 512, 4)
    assert rgba.dtype == np.uint8
    assert int(rgba[25, 25, 3]) == 0
    assert 0 < int(rgba[340, 140, 3]) <= 235

    uri = encode_rgba_png_base64(rgba)
    assert uri.startswith("data:image/png;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert decoded.mode == "RGBA"
    assert decoded.size == (512, 512)


def test_radiological_zone_extraction_orientation() -> None:
    # Viewer-left bottom corresponds to patient's Right Lower Zone.
    cam_rl = np.zeros((224, 224), dtype=np.float32)
    cam_rl[160:215, 10:80] = 0.95
    res_rl = extract_spatial_zones(cam_rl)
    assert "Right Lower Zone" in res_rl["spatial_zones"]
    assert res_rl["peak_activation_coords"][0] < 0.40
    assert res_rl["peak_activation_coords"][1] > 0.67

    # Viewer-right upper corresponds to patient's Left Upper Zone.
    cam_lu = np.zeros((224, 224), dtype=np.float32)
    cam_lu[10:65, 145:215] = 0.90
    res_lu = extract_spatial_zones(cam_lu)
    assert "Left Upper Zone" in res_lu["spatial_zones"]
    assert res_lu["peak_activation_coords"][0] > 0.60
    assert res_lu["peak_activation_coords"][1] < 0.33

    # Center corresponds to Central / Cardiomediastinal Zone.
    cam_center = np.zeros((224, 224), dtype=np.float32)
    cam_center[80:170, 90:135] = 0.92
    res_c = extract_spatial_zones(cam_center)
    assert "Central / Cardiomediastinal Zone" in res_c["spatial_zones"]


def test_faithfulness_and_adebayo_sanity_checks() -> None:
    model = build_model("densenet121_chexpert", pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    explainer = GradCAMPlusPlusExplainer(model, "densenet121_chexpert")
    cam = explainer.generate_cam(x, class_idx=0)

    faith = compute_insertion_deletion_auc(model, x, cam, class_idx=0, steps=5, seed=42)
    for key in (
        "insertion_auc",
        "deletion_auc",
        "random_insertion_auc",
        "random_deletion_auc",
    ):
        assert np.isfinite(faith[key])
    assert len(faith["insertion_curve"]) == 6
    assert len(faith["deletion_curve"]) == 6

    adebayo = run_adebayo_randomization_check(
        model, "densenet121_chexpert", x, class_idx=0, seed=42
    )
    for key in (
        "ssim_head_randomized",
        "ssim_block_randomized",
        "spearman_head_randomized",
        "spearman_block_randomized",
    ):
        assert np.isfinite(adebayo[key])
