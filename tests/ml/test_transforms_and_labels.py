"""Unit tests for medically valid CXR transforms, uncertainty policies, and pos_weight."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from ml.src.datasets.chexpert_dataset import (
    CLASS_SPECIFIC_LSR_MAP,
    compute_pos_weights,
    resolve_labels_and_mask,
)
from ml.src.datasets.transforms import (
    FORBIDDEN_AUGMENTATION_TYPES,
    build_eval_transforms,
    build_train_transforms,
    preprocess_for_xrv,
)
from ml.src.models.registry_specs import TARGET_PATHOLOGIES
from ml.src.training.losses import MaskedBCEWithLogitsLoss


def test_no_forbidden_augmentations_in_pipelines() -> None:
    train_tf = build_train_transforms(image_size=224, use_clahe=False)
    eval_tf = build_eval_transforms(image_size=224, use_clahe=False)

    for pipeline in (train_tf, eval_tf):
        for op in pipeline.transforms:
            assert not isinstance(op, FORBIDDEN_AUGMENTATION_TYPES), (
                f"Forbidden chest X-ray augmentation found: {type(op).__name__}"
            )


@pytest.mark.parametrize("shape", [(320, 390, 3), (250, 400, 3), (512, 512, 3)])
def test_aspect_ratio_preserving_output_shapes_and_xrv_range(
    shape: tuple[int, int, int],
) -> None:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)

    train_out = build_train_transforms(224)(image=img)["image"]
    eval_out = build_eval_transforms(224)(image=img)["image"]
    xrv_out = preprocess_for_xrv(img[:, :, 0], image_size=224)

    assert train_out.shape == (3, 224, 224)
    assert eval_out.shape == (3, 224, 224)
    assert train_out.dtype == torch.float32
    assert xrv_out.shape == (1, 224, 224)
    assert float(xrv_out.min()) >= -1024.0 - 1e-3
    assert float(xrv_out.max()) <= 1024.0 + 1e-3


def test_uncertainty_policies_and_eval_masking() -> None:
    df = pd.DataFrame(
        [
            {
                "Atelectasis": -1.0,
                "Cardiomegaly": -1.0,
                "Consolidation": -1.0,
                "Edema": -1.0,
                "Pleural Effusion": -1.0,
            },
            {
                "Atelectasis": 1.0,
                "Cardiomegaly": 0.0,
                "Consolidation": np.nan,
                "Edema": 1.0,
                "Pleural Effusion": 0.0,
            },
        ]
    )

    t_lsr, m_lsr = resolve_labels_and_mask(df, policy="class_specific_lsr", is_eval=False)
    for idx, col in enumerate(TARGET_PATHOLOGIES):
        assert np.isclose(t_lsr[0, idx], CLASS_SPECIFIC_LSR_MAP[col])
    assert np.all(m_lsr == 1.0)
    assert np.allclose(t_lsr[1], [1.0, 0.0, 0.0, 1.0, 0.0])

    t_zeros, _ = resolve_labels_and_mask(df, policy="u_zeros", is_eval=False)
    assert np.all(t_zeros[0] == 0.0)

    t_ones, _ = resolve_labels_and_mask(df, policy="u_ones", is_eval=False)
    assert np.all(t_ones[0] == 1.0)

    t_ign, m_ign = resolve_labels_and_mask(df, policy="u_ignore", is_eval=False)
    assert np.all(m_ign[0] == 0.0)
    assert np.all(m_ign[1] == 1.0)
    assert np.all(t_ign[0] == 0.0)

    t_eval, m_eval = resolve_labels_and_mask(df, policy="class_specific_lsr", is_eval=True)
    assert np.all(m_eval[0] == 0.0)
    assert np.all(m_eval[1] == 1.0)
    assert np.allclose(t_eval[1], [1.0, 0.0, 0.0, 1.0, 0.0])


def test_compute_pos_weights_and_masked_bce_loss() -> None:
    # 100 samples: col0 has 1 positive -> clipped to 10.0; col1 has 80 positives -> clipped to 1.0.
    targets = np.zeros((100, 5), dtype=np.float32)
    mask = np.ones((100, 5), dtype=np.float32)
    targets[0, 0] = 1.0
    targets[:80, 1] = 1.0
    targets[:50, 2] = 1.0
    targets[:20, 3] = 1.0
    targets[:25, 4] = 1.0

    pw = compute_pos_weights(targets, mask, min_weight=1.0, max_weight=10.0)
    assert pw.shape == (5,)
    assert float(pw[0]) == pytest.approx(10.0)
    assert float(pw[1]) == pytest.approx(1.0)
    assert float(pw[2]) == pytest.approx(1.0)
    assert float(pw[3]) == pytest.approx(4.0)
    assert float(pw[4]) == pytest.approx(3.0)

    criterion = MaskedBCEWithLogitsLoss(pos_weight=pw)
    logits = torch.zeros((2, 5), dtype=torch.float32, requires_grad=True)
    y = torch.tensor([[1.0, 0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0]])
    m = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0, 1.0]])
    loss = criterion(logits, y, m)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
