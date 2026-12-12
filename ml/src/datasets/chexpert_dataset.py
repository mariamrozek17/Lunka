"""PyTorch Dataset, uncertainty label mapping, and class-imbalance pos_weight utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from ml.src.datasets.transforms import (
    build_eval_transforms,
    load_grayscale_as_rgb,
    preprocess_for_xrv,
)
from ml.src.models.registry_specs import TARGET_PATHOLOGIES

UncertaintyPolicy = Literal["class_specific_lsr", "u_zeros", "u_ones", "u_ignore"]

VALID_UNCERTAINTY_POLICIES: tuple[str, ...] = (
    "class_specific_lsr",
    "u_zeros",
    "u_ones",
    "u_ignore",
)

# Grounded in Irvin et al. (AAAI 2019) + Label Smoothing Regularization (Section 2.3.1).
CLASS_SPECIFIC_LSR_MAP: dict[str, float] = {
    "Atelectasis": 0.80,
    "Cardiomegaly": 0.15,
    "Consolidation": 0.15,
    "Edema": 0.80,
    "Pleural Effusion": 0.80,
}


def resolve_labels_and_mask(
    df: pd.DataFrame,
    *,
    policy: UncertaintyPolicy = "class_specific_lsr",
    is_eval: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw CheXpert labels (1, 0, -1, NaN) into target floats and loss/eval masks.

    During evaluation (is_eval=True), unambiguous 1.0/0.0/NaN map to binary 1.0/0.0 with
    mask=1.0, while uncertain (-1) NLP entries are masked out (mask=0.0) so metrics are
    computed strictly on unambiguous ground truth.
    """
    if policy not in VALID_UNCERTAINTY_POLICIES:
        raise ValueError(
            f"Unsupported uncertainty policy '{policy}'. "
            f"Expected one of {VALID_UNCERTAINTY_POLICIES}."
        )

    raw = df[list(TARGET_PATHOLOGIES)].to_numpy(dtype=np.float32, copy=True)
    nan_mask = np.isnan(raw)
    raw[nan_mask] = 0.0

    targets = raw.copy()
    mask = np.ones_like(targets, dtype=np.float32)
    uncertain = raw == -1.0

    if is_eval:
        targets[uncertain] = 0.0
        mask[uncertain] = 0.0
        return targets, mask

    if policy == "u_zeros":
        targets[uncertain] = 0.0
    elif policy == "u_ones":
        targets[uncertain] = 1.0
    elif policy == "u_ignore":
        targets[uncertain] = 0.0
        mask[uncertain] = 0.0
    elif policy == "class_specific_lsr":
        for col_idx, pathology in enumerate(TARGET_PATHOLOGIES):
            col_uncertain = uncertain[:, col_idx]
            if np.any(col_uncertain):
                targets[col_uncertain, col_idx] = CLASS_SPECIFIC_LSR_MAP[pathology]

    return targets, mask


def compute_pos_weights(
    targets: np.ndarray,
    mask: np.ndarray,
    *,
    min_weight: float = 1.0,
    max_weight: float = 10.0,
) -> torch.Tensor:
    """Compute clipped per-class pos_weight = N_neg / max(N_pos, 1) on valid masked entries."""
    valid = mask > 0.0
    pos_counts = ((targets >= 0.5) & valid).sum(axis=0).astype(np.float64)
    neg_counts = ((targets < 0.5) & valid).sum(axis=0).astype(np.float64)

    weights = neg_counts / np.maximum(pos_counts, 1.0)
    clipped = np.clip(weights, min_weight, max_weight)
    return torch.tensor(clipped, dtype=torch.float32)


def resolve_chexpert_image_path(data_root: str | Path, rel_path: str) -> Path:
    """Resolve CheXpert CSV relative Path under either raw parent dir or CheXpert-v1.0-small/."""
    root = Path(data_root)
    rel = Path(rel_path)

    direct = root / rel
    if direct.exists():
        return direct

    parts = rel.parts
    if parts and parts[0].lower().startswith("chexpert-v1.0"):
        stripped = root / Path(*parts[1:])
        if stripped.exists():
            return stripped

    return direct


class CheXpertDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset for frontal CheXpert-v1.0-small split CSVs."""

    def __init__(
        self,
        csv_path: str | Path,
        data_root: str | Path,
        *,
        transform: Callable[..., dict[str, Any]] | None = None,
        uncertainty_policy: UncertaintyPolicy = "class_specific_lsr",
        is_eval: bool = False,
        model_mode: Literal["timm", "xrv"] = "timm",
        image_size: int = 224,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.data_root = Path(data_root)
        self.df = pd.read_csv(self.csv_path)
        self.model_mode = model_mode
        self.image_size = image_size
        self.is_eval = is_eval
        self.uncertainty_policy = uncertainty_policy

        if transform is not None:
            self.transform = transform
        elif model_mode == "timm":
            self.transform = build_eval_transforms(image_size=image_size)
        else:
            self.transform = None

        self.targets, self.masks = resolve_labels_and_mask(
            self.df,
            policy=uncertainty_policy,
            is_eval=is_eval,
        )
        self.paths = self.df["Path"].astype(str).tolist()
        self.patient_ids = (
            self.df["patient_id"].astype(str).tolist()
            if "patient_id" in self.df.columns
            else [""] * len(self.df)
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rel_path = self.paths[idx]
        full_path = resolve_chexpert_image_path(self.data_root, rel_path)

        if self.model_mode == "xrv":
            with Image.open(full_path) as img:
                gray = np.asarray(img.convert("L"), dtype=np.uint8)
            tensor_img = preprocess_for_xrv(gray, image_size=self.image_size)
        else:
            rgb_img = load_grayscale_as_rgb(full_path)
            assert self.transform is not None
            tensor_img = self.transform(image=rgb_img)["image"]

        return {
            "image": tensor_img,
            "labels": torch.from_numpy(self.targets[idx]).float(),
            "mask": torch.from_numpy(self.masks[idx]).float(),
            "path": rel_path,
            "patient_id": self.patient_ids[idx],
        }
