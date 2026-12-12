"""Unit tests for Platt calibration, zero-leakage guards, DeLong, bootstrap CIs, plots & Swin."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from ml.src.datasets.chexpert_splits import (
    create_patient_stratified_splits,
    save_splits_with_checksums,
)
from ml.src.evaluation.calibration import (
    apply_platt_scaling,
    compute_calibration_metrics,
    find_f1_optimal_thresholds,
    find_youden_j_thresholds,
    fit_platt_scaling,
    load_calibration_artifacts,
    save_calibration_artifacts,
    sigmoid_np,
)
from ml.src.evaluation.metrics import (
    delong_compare_models,
    delong_roc_test,
    evaluate_by_subgroup,
    evaluate_predictions,
    patient_clustered_bootstrap_ci,
)
from ml.src.evaluation.plots import (
    plot_gradcam_comparison_grid,
    plot_pr_curves,
    plot_reliability_diagrams,
    plot_roc_curves,
)
from ml.src.models.registry_specs import TARGET_PATHOLOGIES
from ml.src.training.trainer import TrainConfig, Trainer, load_train_config


def test_platt_scaling_preserves_auroc_reduces_ece_and_enforces_xrv_guard(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    n = 1200
    y = rng.binomial(1, 0.20, size=(n, 5)).astype(np.float32)
    mask = np.ones((n, 5), dtype=np.float32)

    # Simulate overconfident pos_weight-shifted logits: z = 2.0 * (2y - 1) + 1.8 + noise.
    logits = 2.0 * (2.0 * y - 1.0) + 1.8 + rng.normal(0.0, 1.1, size=(n, 5))

    with pytest.raises(ValueError, match="Zero-leakage policy"):
        fit_platt_scaling(logits, y, mask, model_id="xrv_densenet121_chex")

    platt = fit_platt_scaling(logits[:600], y[:600], mask[:600], model_id="densenet121_chexpert")
    raw_test = sigmoid_np(logits[600:])
    cal_test = apply_platt_scaling(logits[600:], platt)
    y_test = y[600:]
    m_test = mask[600:]

    for idx in range(5):
        auc_raw = roc_auc_score(y_test[:, idx], raw_test[:, idx])
        auc_cal = roc_auc_score(y_test[:, idx], cal_test[:, idx])
        assert auc_cal == pytest.approx(auc_raw, abs=1e-12)

    cal_before = compute_calibration_metrics(y_test, raw_test, m_test, n_bins=15)
    cal_after = compute_calibration_metrics(y_test, cal_test, m_test, n_bins=15)
    assert cal_after["macro_ece"] < cal_before["macro_ece"]
    assert cal_after["macro_brier_score"] < cal_before["macro_brier_score"]

    youden = find_youden_j_thresholds(y_test, cal_test, m_test)
    f1_thr = find_f1_optimal_thresholds(y_test, cal_test, m_test)
    assert all(0.0 < v < 1.0 for v in youden.values())
    assert all(0.0 < v < 1.0 for v in f1_thr.values())

    saved_path = save_calibration_artifacts(
        {"platt": platt, "youden": youden},
        tmp_path / "calibration_and_thresholds.json",
    )
    loaded = load_calibration_artifacts(saved_path)
    assert loaded["youden"] == youden


def test_delong_test_bootstrap_ci_and_subgroup_metrics(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 400
    y = rng.binomial(1, 0.30, size=n)
    strong = y * 1.8 + rng.normal(0.0, 0.7, size=n)
    weak = y * 0.4 + rng.normal(0.0, 1.0, size=n)

    same = delong_roc_test(y, strong, strong)
    assert same["auc_a"] == pytest.approx(roc_auc_score(y, strong), abs=1e-12)
    assert same["p_value"] == pytest.approx(1.0)

    diff = delong_roc_test(y, strong, weak)
    assert diff["auc_a"] > diff["auc_b"]
    assert diff["p_value"] < 0.001

    # Multi-label wrapper + bootstrap + evaluate_predictions + plots
    y_mat = rng.binomial(1, 0.30, size=(n, 5)).astype(np.float32)
    mask_mat = np.ones((n, 5), dtype=np.float32)
    probs_a = sigmoid_np(y_mat * 1.6 + rng.normal(0.0, 0.8, size=(n, 5)))
    probs_b = sigmoid_np(y_mat * 0.5 + rng.normal(0.0, 1.0, size=(n, 5)))
    pids = [f"patient{i // 2:04d}" for i in range(n)]

    delong_multi = delong_compare_models(y_mat, probs_a, probs_b, mask_mat)
    assert set(delong_multi.keys()) == set(TARGET_PATHOLOGIES)

    thresholds = {p: 0.5 for p in TARGET_PATHOLOGIES}
    report = evaluate_predictions(
        y_mat,
        probs_a,
        mask_mat,
        thresholds,
        patient_ids=pids,
        n_bootstrap=50,
        ece_bins=10,
        seed=42,
    )
    ci = report["bootstrap_ci"]["macro_auroc_ci95"]
    assert ci[0] <= report["macro_auroc"] <= ci[1]

    meta_df = pd.DataFrame({"Sex": ["Male" if i % 2 == 0 else "Female" for i in range(n)]})
    sub = evaluate_by_subgroup(meta_df, y_mat, probs_a, mask_mat, "Sex")
    assert set(sub.keys()) == {"Female", "Male"}

    # Verify plotting utilities write non-empty PNG files cleanly.
    roc_path = plot_roc_curves({"Model A": report["roc_curves"]}, tmp_path / "roc.png")
    pr_path = plot_pr_curves({"Model A": report["pr_curves"]}, tmp_path / "pr.png")
    rel_path = plot_reliability_diagrams(
        report["calibration"], report["calibration"], "Model A", tmp_path / "rel.png"
    )
    grid_path = plot_gradcam_comparison_grid(
        np.zeros((512, 512, 3), dtype=np.uint8),
        {"Model A": np.zeros((512, 512, 4), dtype=np.uint8)},
        "Pleural Effusion",
        tmp_path / "grid.png",
    )
    for fig_path in (roc_path, pr_path, rel_path, grid_path):
        assert fig_path.exists() and fig_path.stat().st_size > 0

    boot_only = patient_clustered_bootstrap_ci(
        y_mat, probs_a, mask_mat, pids, n_bootstrap=30, seed=42
    )
    assert boot_only["n_bootstrap"] == 30


def test_swin_tiny_yaml_and_smoke_training_on_rtx(tmp_path: Path) -> None:
    cfg_file = load_train_config(Path("ml/configs/swin_tiny_chexpert.yaml"))
    assert cfg_file.model_id == "swin_tiny_chexpert"
    assert cfg_file.batch_size == 32
    assert cfg_file.grad_accum_steps == 2
    assert cfg_file.num_workers == 4
    assert cfg_file.amp_dtype == "bfloat16"

    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available for Swin-Tiny RTX smoke test.")

    raw_dir = tmp_path / "raw" / "CheXpert-v1.0-small"
    splits_dir = tmp_path / "splits"
    ckpt_dir = tmp_path / "checkpoints"
    mlflow_db = tmp_path / "mlruns" / "mlflow.db"
    mlflow_artifacts = tmp_path / "mlruns" / "artifacts"

    rng = np.random.default_rng(123)

    def _make_rows(num_patients: int, offset: int, tag: str) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for idx in range(num_patients):
            pid = f"patient{offset + idx:05d}"
            rel_path = f"CheXpert-v1.0-small/{tag}/{pid}/study1/view1_frontal.jpg"
            img_path = tmp_path / "raw" / rel_path
            img_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(
                rng.integers(0, 256, size=(240, 280), dtype=np.uint8), mode="L"
            ).save(img_path)
            row: dict[str, object] = {
                "Path": rel_path,
                "Frontal/Lateral": "Frontal",
                "AP/PA": "PA",
            }
            for c_idx, col in enumerate(TARGET_PATHOLOGIES):
                row[col] = 1.0 if (idx + c_idx) % 2 == 0 else 0.0
            rows.append(row)
        return pd.DataFrame(rows)

    splits = create_patient_stratified_splits(
        _make_rows(15, 1, "train"),
        _make_rows(4, 900, "valid"),
        seed=42,
    )
    save_splits_with_checksums(splits, splits_dir)

    cfg = TrainConfig(
        model_id="swin_tiny_chexpert",
        seed=42,
        pretrained=False,
        data_root=str(raw_dir),
        splits_dir=str(splits_dir),
        epochs=1,
        stage1_epochs=1,
        batch_size=4,
        grad_accum_steps=1,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        use_amp=True,
        amp_dtype="bfloat16",
        checkpoint_dir=str(ckpt_dir),
        mlflow_tracking_uri=f"sqlite:///{mlflow_db.as_posix()}",
        mlflow_artifact_dir=str(mlflow_artifacts),
        mlflow_experiment_name="swin-smoke-exp",
        max_train_batches=2,
        max_val_batches=1,
    )
    summary = Trainer(cfg, device_str="cuda").fit()
    assert (ckpt_dir / "swin_tiny_chexpert" / "best.pt").exists()
    assert summary["peak_vram_mb"] > 0.0
