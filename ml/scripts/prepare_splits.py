"""CLI script to generate zero-leakage patient-stratified CheXpert-v1.0-small splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.src.datasets.chexpert_splits import (  # noqa: E402
    create_patient_stratified_splits,
    save_splits_with_checksums,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate strict patient-grouped CheXpert-v1.0-small splits."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("ml/data/raw/CheXpert-v1.0-small"),
        help="Path to extracted CheXpert-v1.0-small directory containing train.csv & valid.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ml/data/splits"),
        help="Directory where frozen split CSVs and SHA-256 checksums are saved.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for patient-level stratified splitting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_csv = args.raw_dir / "train.csv"
    valid_csv = args.raw_dir / "valid.csv"

    if not train_csv.exists() or not valid_csv.exists():
        raise FileNotFoundError(
            f"CheXpert CSVs not found under '{args.raw_dir}'. "
            "Place extracted CheXpert-v1.0-small files (train.csv, valid.csv, train/, valid/) "
            "at ml/data/raw/CheXpert-v1.0-small/ before running prepare_splits.py."
        )

    train_df = pd.read_csv(train_csv)
    valid_df = pd.read_csv(valid_csv)

    splits = create_patient_stratified_splits(train_df, valid_df, seed=args.seed)
    checksum_path = save_splits_with_checksums(splits, args.output_dir)

    print(f"Saved frozen CheXpert splits to: {args.output_dir}")
    print(f"Checksum manifest: {checksum_path}")
    for name, df in splits.items():
        n_patients = df["patient_id"].nunique()
        print(f"  - {name:16s}: {len(df):7d} frontal images | {n_patients:6d} unique patients")


if __name__ == "__main__":
    main()
