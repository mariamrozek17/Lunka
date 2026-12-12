"""Grad-CAM++ visual explainability, radiological zone extraction, and faithfulness audits."""

from ml.src.xai.faithfulness import (
    compute_insertion_deletion_auc,
    run_adebayo_randomization_check,
)
from ml.src.xai.gradcam import (
    SUPPORTED_COLORMAPS,
    GradCAMPlusPlusExplainer,
    encode_rgba_png_base64,
    get_gradcam_target_layers,
    render_rgba_heatmap,
    swin_reshape_transform,
)
from ml.src.xai.zone_extractor import RADIOLOGICAL_ZONES, extract_spatial_zones

__all__ = [
    "RADIOLOGICAL_ZONES",
    "SUPPORTED_COLORMAPS",
    "GradCAMPlusPlusExplainer",
    "compute_insertion_deletion_auc",
    "encode_rgba_png_base64",
    "extract_spatial_zones",
    "get_gradcam_target_layers",
    "render_rgba_heatmap",
    "run_adebayo_randomization_check",
    "swin_reshape_transform",
]
