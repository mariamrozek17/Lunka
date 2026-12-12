"""Unit tests for strict patient-level CheXpert splitting and zero-leakage assertions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.src.datasets.chexpert_splits import (
    create_patient_stratified_splits,
    extract_patient_id,
    filter_frontal_views,
    save_splits_with_checksums,
    verify_split_checksums,
    verify_zero_patient_leakage,
)
from ml.src.models.registry_specs import TARGET_PATHOLOGIES


def _build_synthetic_chexpert_df(
    *,
    num_patients: int,
    patient_offset: int,
    split_tag: str,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for p_idx in range(num_patients):
        pid = f"patient{patient_offset + p_idx:05d}"
        # Give each patient 2 frontal views and 1 lateral view to test grouping + filtering.
        for view_num, orientation in enumerate(["Frontal", "Frontal", "Lateral"], start=1):
            row: dict[str, object] = {
                "Path": f"CheXpert-v1.0-small/{split_tag}/{pid}/study1/view{view_num}.jpg",
                "Frontal/Lateral": orientation,
                "AP/PA": "PA" if orientation == "Frontal" else "",
            }
            for col in TARGET_PATHOLOGIES:
                row[col] = float(rng.choice([0.0, 1.0, -1.0, np.nan], p=[0.55, 0.25, 0.10, 0.10]))
            rows.append(row)
    return pd.DataFrame(rows)


def test_extract_patient_id_and_frontal_filter() -> None:
    assert (
        extract_patient_id("CheXpert-v1.0-small/train/patient00421/study2/view1_frontal.jpg")
        == "patient00421"
    )
    with pytest.raises(ValueError):
        extract_patient_id("invalid/path/image.jpg")

    df = _build_synthetic_chexpert_df(num_patients=10, patient_offset=1, split_tag="train")
    frontal = filter_frontal_views(df)
    assert len(frontal) == 20
    assert (frontal["Frontal/Lateral"] == "Frontal").all()
    assert frontal["patient_id"].nunique() == 10


def test_patient_stratified_splits_ratios_and_zero_leakage(tmp_path: Path) -> None:
    train_raw = _build_synthetic_chexpert_df(
        num_patients=100, patient_offset=1, split_tag="train", seed=42
    )
    valid_raw = _build_synthetic_chexpert_df(
        num_patients=15, patient_offset=1000, split_tag="valid", seed=99
    )

    splits = create_patient_stratified_splits(train_raw, valid_raw, seed=42)
    assert splits["train"]["patient_id"].nunique() == 80
    assert splits["val"]["patient_id"].nunique() == 10
    assert splits["internal_test"]["patient_id"].nunique() == 10
    assert splits["gold_test_valid"]["patient_id"].nunique() == 15

    verify_zero_patient_leakage(splits)

    # Save frozen CSVs and verify SHA-256 tamper detection.
    save_splits_with_checksums(splits, tmp_path)
    assert verify_split_checksums(tmp_path) is True

    (tmp_path / "val_split.csv").write_text("tampered\n", encoding="utf-8")
    assert verify_split_checksums(tmp_path) is False


def test_verify_zero_patient_leakage_catches_overlap() -> None:
    train_raw = _build_synthetic_chexpert_df(
        num_patients=50, patient_offset=1, split_tag="train", seed=7
    )
    valid_raw = _build_synthetic_chexpert_df(
        num_patients=10, patient_offset=500, split_tag="valid", seed=11
    )
    splits = create_patient_stratified_splits(train_raw, valid_raw, seed=42)

    # Inject a patient from train into val.
    leaked_row = splits["train"].iloc[[0]].copy()
    splits["val"] = pd.concat([splits["val"], leaked_row], ignore_index=True)

    with pytest.raises(AssertionError, match="Patient leakage detected"):
        verify_zero_patient_leakage(splits)
