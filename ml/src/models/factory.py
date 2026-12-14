"""Unified model factory and parameter-group helpers for timm and TorchXRayVision."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn
import torchxrayvision as xrv

from ml.src.models.registry_specs import (
    NUM_CLASSES,
    TARGET_PATHOLOGIES,
    XRV_PATHOLOGY_NAME_MAP,
    get_model_spec,
)


class XRVLogitAdapter(nn.Module):
    """Wraps a TorchXRayVision DenseNet to emit 5 aligned raw logits in CheXpert order.

    Crucially disables XRV's internal ``op_threshs`` piecewise ``op_norm`` rescaling
    and ``apply_sigmoid`` so outputs are pure raw logits compatible with calibration,
    AUROC evaluation, and Grad-CAM++ gradient computation.
    """

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

        raw_pathologies = getattr(backbone, "pathologies", None)
        pathologies = (
            list(raw_pathologies) if raw_pathologies else list(xrv.datasets.default_pathologies)
        )

        target_indices: list[int] = []
        for target_name in TARGET_PATHOLOGIES:
            xrv_name = XRV_PATHOLOGY_NAME_MAP[target_name]
            if xrv_name not in pathologies:
                raise ValueError(
                    f"Pathology '{xrv_name}' not found in XRV model pathologies: {pathologies}"
                )
            target_indices.append(pathologies.index(xrv_name))

        self.target_indices = target_indices

        # Preserve published native operating thresholds before clearing op_threshs on the backbone.
        raw_op_threshs = getattr(backbone, "op_threshs", None)
        native_threshs: list[float] = []
        for idx in target_indices:
            val = 0.5
            if raw_op_threshs is not None and idx < len(raw_op_threshs):
                candidate = float(raw_op_threshs[idx])
                if not math.isnan(candidate) and 0.0 < candidate < 1.0:
                    val = candidate
            native_threshs.append(val)
        self.register_buffer(
            "native_op_threshs",
            torch.tensor(native_threshs, dtype=torch.float32),
        )

        # Force pure raw-logit forward pass.
        self.backbone.op_threshs = None
        self.backbone.apply_sigmoid = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return aligned raw logits with shape [B, 5]."""
        logits_all = self.backbone(x)
        return logits_all[:, self.target_indices]


def build_model(
    model_id: str,
    *,
    pretrained: bool = True,
    checkpoint_path: str | Path | None = None,
    drop_rate: float | None = None,
    drop_path_rate: float | None = None,
) -> nn.Module:
    """Instantiate a registered model by ID and optionally load a fine-tuned checkpoint."""
    spec = get_model_spec(model_id)

    if spec.source == "timm":
        eff_drop_rate = spec.drop_rate if drop_rate is None else drop_rate
        eff_drop_path = spec.drop_path_rate if drop_path_rate is None else drop_path_rate
        kwargs: dict[str, Any] = {
            "pretrained": pretrained,
            "num_classes": NUM_CLASSES,
            "drop_rate": eff_drop_rate,
        }
        if eff_drop_path > 0.0:
            kwargs["drop_path_rate"] = eff_drop_path

        model = timm.create_model(spec.backbone_name, **kwargs)
    elif spec.source == "torchxrayvision":
        weights = spec.backbone_name if pretrained else None
        xrv_backbone = xrv.models.DenseNet(weights=weights)
        model = XRVLogitAdapter(xrv_backbone)
    else:
        raise ValueError(f"Unsupported model source '{spec.source}' for '{model_id}'.")

    if checkpoint_path is not None:
        ckpt_file = Path(checkpoint_path)
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        state_dict = (
            payload["model_state_dict"]
            if isinstance(payload, dict) and "model_state_dict" in payload
            else payload
        )
        model.load_state_dict(state_dict, strict=True)

    return model


def get_classifier_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return trainable parameters belonging to the final classification head."""
    if hasattr(model, "get_classifier"):
        classifier = model.get_classifier()
        if isinstance(classifier, nn.Module):
            return list(classifier.parameters())
    if hasattr(model, "head") and isinstance(model.head, nn.Module):
        return list(model.head.parameters())
    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Module):
        return list(model.classifier.parameters())
    raise ValueError(f"Could not locate classifier head on model type {type(model).__name__}.")


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze backbone parameters while keeping the classification head trainable."""
    head_param_ids = {id(param) for param in get_classifier_parameters(model)}
    for param in model.parameters():
        if id(param) in head_param_ids:
            param.requires_grad = True
        else:
            param.requires_grad = trainable


def build_discriminative_param_groups(
    model: nn.Module,
    *,
    lr_backbone: float,
    lr_head: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with separate learning rates for backbone and head."""
    head_param_ids = {id(param) for param in get_classifier_parameters(model)}
    backbone_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []

    for param in model.parameters():
        if not param.requires_grad:
            continue
        if id(param) in head_param_ids:
            head_params.append(param)
        else:
            backbone_params.append(param)

    groups: list[dict[str, Any]] = []
    if backbone_params:
        groups.append(
            {"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay}
        )
    if head_params:
        groups.append({"params": head_params, "lr": lr_head, "weight_decay": weight_decay})
    return groups
