"""Authoritative MVP model specifications and target pathology mappings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TARGET_PATHOLOGIES: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
)

NUM_CLASSES: int = len(TARGET_PATHOLOGIES)

# TorchXRayVision exposes "Effusion" for CheXpert's "Pleural Effusion".
XRV_PATHOLOGY_NAME_MAP: dict[str, str] = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Pleural Effusion": "Effusion",
}


@dataclass(frozen=True)
class ModelSpec:
    """Immutable specification for a registered MVP classification model."""

    model_id: str
    display_name: str
    family: Literal["CNN", "ViT", "Reference CNN"]
    backbone_name: str
    source: Literal["timm", "torchxrayvision"]
    input_size: tuple[int, int]
    is_reference: bool
    calibration_method: Literal["platt_scaling", "none_raw_sigmoid"]
    threshold_strategy: Literal["youden_j", "xrv_native_op_threshs"]
    drop_rate: float = 0.2
    drop_path_rate: float = 0.0


MVP_MODEL_SPECS: dict[str, ModelSpec] = {
    "densenet121_chexpert": ModelSpec(
        model_id="densenet121_chexpert",
        display_name="DenseNet-121 (Custom Fine-Tuned CNN)",
        family="CNN",
        backbone_name="densenet121.ra_in1k",
        source="timm",
        input_size=(224, 224),
        is_reference=False,
        calibration_method="platt_scaling",
        threshold_strategy="youden_j",
        drop_rate=0.2,
        drop_path_rate=0.0,
    ),
    "swin_tiny_chexpert": ModelSpec(
        model_id="swin_tiny_chexpert",
        display_name="Swin-Tiny (Custom Fine-Tuned ViT)",
        family="ViT",
        backbone_name="swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
        source="timm",
        input_size=(224, 224),
        is_reference=False,
        calibration_method="platt_scaling",
        threshold_strategy="youden_j",
        drop_rate=0.2,
        drop_path_rate=0.2,
    ),
    "xrv_densenet121_chex": ModelSpec(
        model_id="xrv_densenet121_chex",
        display_name="TorchXRayVision DenseNet-121 (Medical Reference)",
        family="Reference CNN",
        backbone_name="densenet121-res224-chex",
        source="torchxrayvision",
        input_size=(224, 224),
        is_reference=True,
        calibration_method="none_raw_sigmoid",
        threshold_strategy="xrv_native_op_threshs",
        drop_rate=0.0,
        drop_path_rate=0.0,
    ),
    "xrv_densenet121_mimic": ModelSpec(
        model_id="xrv_densenet121_mimic",
        display_name="TorchXRayVision DenseNet-121 (MIMIC-CXR Zero-Shot Reference)",
        family="Reference CNN",
        backbone_name="densenet121-res224-mimic_ch",
        source="torchxrayvision",
        input_size=(224, 224),
        is_reference=True,
        calibration_method="platt_scaling",
        threshold_strategy="youden_j",
        drop_rate=0.0,
        drop_path_rate=0.0,
    ),
}


def get_model_spec(model_id: str) -> ModelSpec:
    """Look up an MVP ModelSpec by identifier."""
    if model_id not in MVP_MODEL_SPECS:
        valid = ", ".join(sorted(MVP_MODEL_SPECS))
        raise KeyError(f"Unknown model_id '{model_id}'. Registered MVP models: {valid}")
    return MVP_MODEL_SPECS[model_id]
