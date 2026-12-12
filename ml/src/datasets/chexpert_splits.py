"""Strict patient-level stratified splitting and zero-leakage verification for CheXpert."""

from __future__ import annotations

import hashlib
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from ml.src.models.registry_specs import TARGET_PATHOLOGIES

PATIENT_ID_REGEX = re.compile(r"(patient\d+)")

SPLIT_FILENAMES: dict[str, str] = {
    "train": "train_split.csv",
    "val": "val_split.csv",
    "internal_test": "internal_test_split.csv",
    "gold_test_valid": "gold_test_valid.csv",
}


def extract_patient_id(path_str: str) -> str:
    """Extract canonical CheXpert patient_id (e.g., 'patient00001') from image Path."""
    match = PATIENT_ID_REGEX.search(str(path_str))
    if match is None:
        raise ValueError(f"Could not extract patient_id from CheXpert path: '{path_str}'")
    return match.group(1)


def filter_frontal_views(df: pd.DataFrame) -> pd.DataFrame:
    """Filter CheXpert metadata strictly to Frontal views and attach 'patient_id'."""
    if "Frontal/Lateral" not in df.columns:
        raise ValueError("Expected 'Frontal/Lateral' column in CheXpert CSV.")
    if "Path" not in df.columns:
        raise ValueError("Expected 'Path' column in CheXpert CSV.")

    frontal = df[df["Frontal/Lateral"].astype(str).str.strip() == "Frontal"].copy()
    if frontal.empty:
        raise ValueError("No Frontal chest radiographs found after filtering.")

    frontal["patient_id"] = frontal["Path"].map(extract_patient_id)
    return frontal.reset_index(drop=True)


def create_patient_stratified_splits(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    *,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Create strict patient-grouped 80/10/10 splits plus untouched gold_test_valid.

    Partition mapping across 10 multi-label stratified patient folds:
    - Fold 0 -> val (10% of train.csv patients)
    - Fold 1 -> internal_test (10% of train.csv patients)
    - Folds 2..9 -> train (80% of train.csv patients)
    - valid_df (Frontal only) -> gold_test_valid (untouched radiologist consensus)
    """
    train_frontal = filter_frontal_views(train_df)
    gold_valid = filter_frontal_views(valid_df)

    # Guard against accidental patient overlap between raw train.csv and valid.csv.
    gold_patients = set(gold_valid["patient_id"].unique())
    train_frontal = train_frontal[~train_frontal["patient_id"].isin(gold_patients)].copy()

    # Aggregate patient-level binary presence (== 1.0) across the 5 target pathologies.
    patient_df = (
        train_frontal.groupby("patient_id", sort=True)[list(TARGET_PATHOLOGIES)]
        .apply(lambda grp: (grp == 1.0).any(axis=0).astype(np.int64))
        .reset_index()
    )

    unique_patients = patient_df["patient_id"].to_numpy()
    if len(unique_patients) < 10:
        raise ValueError(
            f"Need at least 10 unique patients for 80/10/10 splitting, got {len(unique_patients)}."
        )

    y_strat = patient_df[list(TARGET_PATHOLOGIES)].to_numpy(dtype=np.int64)
    x_dummy = np.zeros((len(unique_patients), 1), dtype=np.int64)

    mskf = MultilabelStratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    val_patients: set[str] = set()
    internal_test_patients: set[str] = set()
    train_patients: set[str] = set()

    for fold_idx, (_, fold_val_idx) in enumerate(mskf.split(x_dummy, y_strat)):
        fold_patient_ids = set(unique_patients[fold_val_idx].tolist())
        if fold_idx == 0:
            val_patients.update(fold_patient_ids)
        elif fold_idx == 1:
            internal_test_patients.update(fold_patient_ids)
        else:
            train_patients.update(fold_patient_ids)

    splits: dict[str, pd.DataFrame] = {
        "train": train_frontal[train_frontal["patient_id"].isin(train_patients)]
        .reset_index(drop=True),
        "val": train_frontal[train_frontal["patient_id"].isin(val_patients)]
        .reset_index(drop=True),
        "internal_test": train_frontal[
            train_frontal["patient_id"].isin(internal_test_patients)
        ].reset_index(drop=True),
        "gold_test_valid": gold_valid.reset_index(drop=True),
    }

    verify_zero_patient_leakage(splits)
    return splits


def verify_zero_patient_leakage(splits: dict[str, pd.DataFrame]) -> None:
    """Assert non-empty Frontal-only splits and strictly disjoint patient_id sets."""
    expected_keys = set(SPLIT_FILENAMES.keys())
    if set(splits.keys()) != expected_keys:
        raise ValueError(
            f"Expected split keys {sorted(expected_keys)}, got {sorted(splits.keys())}"
        )

    patient_sets: dict[str, set[str]] = {}
    for name, df in splits.items():
        if df.empty:
            raise ValueError(f"Split '{name}' is empty.")
        if "patient_id" not in df.columns:
            raise ValueError(f"Split '{name}' is missing 'patient_id' column.")
        if "Frontal/Lateral" in df.columns:
            non_frontal = df[df["Frontal/Lateral"].astype(str).str.strip() != "Frontal"]
            if not non_frontal.empty:
                raise ValueError(f"Split '{name}' contains {len(non_frontal)} non-Frontal rows.")
        patient_sets[name] = set(df["patient_id"].astype(str).unique())

    for left, right in combinations(sorted(patient_sets.keys()), 2):
        overlap = patient_sets[left] & patient_sets[right]
        if overlap:
            sample = sorted(overlap)[:5]
            raise AssertionError(
                f"Patient leakage detected between '{left}' and '{right}': "
                f"{len(overlap)} shared patients (e.g., {sample})."
            )


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_splits_with_checksums(
    splits: dict[str, pd.DataFrame],
    output_dir: str | Path,
) -> Path:
    """Write frozen split CSV manifests and a SHA-256 integrity manifest."""
    verify_zero_patient_leakage(splits)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    checksum_lines: list[str] = []
    for split_name, filename in SPLIT_FILENAMES.items():
        csv_path = out_path / filename
        splits[split_name].to_csv(csv_path, index=False)
        digest = _sha256_file(csv_path)
        checksum_lines.append(f"{digest}  {filename}")

    checksum_path = out_path / "split_checksums.sha256"
    checksum_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return checksum_path


def verify_split_checksums(splits_dir: str | Path) -> bool:
    """Verify frozen split CSVs against split_checksums.sha256."""
    base_dir = Path(splits_dir)
    checksum_path = base_dir / "split_checksums.sha256"
    if not checksum_path.exists():
        raise FileNotFoundError(f"Missing checksum manifest: {checksum_path}")

    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        expected_digest, filename = stripped.split(None, 1)
        target_file = base_dir / filename.strip()
        if not target_file.exists():
            return False
        if _sha256_file(target_file) != expected_digest:
            return False
    return True
