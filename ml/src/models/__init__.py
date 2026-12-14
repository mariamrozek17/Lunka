"""Model specifications and factory builders for chest X-ray classifiers."""

from __future__ import annotations

from ml.src.models.factory import (
    XRVLogitAdapter,
    build_discriminative_param_groups,
    build_model,
    get_classifier_parameters,
    set_backbone_trainable,
)
from ml.src.models.registry_specs import (
    MODEL_SPECS,
    NUM_CLASSES,
    TARGET_PATHOLOGIES,
    XRV_PATHOLOGY_NAME_MAP,
    ModelSpec,
    get_model_spec,
)

__all__ = [
    "MODEL_SPECS",
    "NUM_CLASSES",
    "TARGET_PATHOLOGIES",
    "XRV_PATHOLOGY_NAME_MAP",
    "ModelSpec",
    "XRVLogitAdapter",
    "build_discriminative_param_groups",
    "build_model",
    "get_classifier_parameters",
    "get_model_spec",
    "set_backbone_trainable",
]
