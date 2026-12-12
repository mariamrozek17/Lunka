"""Model specifications and factory builders for MVP chest X-ray classifiers."""

from ml.src.models.factory import (
    XRVLogitAdapter,
    build_discriminative_param_groups,
    build_model,
    get_classifier_parameters,
    set_backbone_trainable,
)
from ml.src.models.registry_specs import (
    MVP_MODEL_SPECS,
    NUM_CLASSES,
    TARGET_PATHOLOGIES,
    XRV_PATHOLOGY_NAME_MAP,
    ModelSpec,
    get_model_spec,
)

__all__ = [
    "MVP_MODEL_SPECS",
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
