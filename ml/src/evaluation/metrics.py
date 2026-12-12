"""Statistical evaluation metrics: AUROC, PR-AUC, F1, Sens/Spec, Bootstrap CIs & DeLong test."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from ml.src.evaluation.calibration import compute_calibration_metrics
from ml.src.models.registry_specs import TARGET_PATHOLOGIES


def _delong_structural_components(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute AUROC and DeLong structural components (V10 for positives, V01 for negatives)."""
    m = len(pos_scores)
    n = len(neg_scores)
    pooled = np.concatenate([pos_scores, neg_scores])

    tz = rankdata(pooled, method="average")
    tx = rankdata(pos_scores, method="average")
    ty = rankdata(neg_scores, method="average")

    v10 = (tz[:m] - tx) / float(n)
    v01 = 1.0 - (tz[m:] - ty) / float(m)
    auc = float(np.mean(v10))
    return auc, v10, v01


def delong_roc_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, float]:
    """Perform exact two-sided paired DeLong test comparing two models' AUROCs."""
    yt = (np.asarray(y_true, dtype=np.float64) >= 0.5).astype(np.int64)
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)

    pos_mask = yt == 1
    neg_mask = yt == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        return {
            "auc_a": float("nan"),
            "auc_b": float("nan"),
            "auc_diff": float("nan"),
            "se_diff": float("nan"),
            "z_score": float("nan"),
            "p_value": 1.0,
        }

    auc_a, v10_a, v01_a = _delong_structural_components(pa[pos_mask], pa[neg_mask])
    auc_b, v10_b, v01_b = _delong_structural_components(pb[pos_mask], pb[neg_mask])

    sx = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    sy = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    cov = sx / float(m) + sy / float(n)

    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    auc_diff = float(auc_a - auc_b)

    if var_diff <= 1e-15:
        return {
            "auc_a": auc_a,
            "auc_b": auc_b,
            "auc_diff": auc_diff,
            "se_diff": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
        }

    se_diff = math.sqrt(var_diff)
    z_score = auc_diff / se_diff
    p_value = float(2.0 * norm.sf(abs(z_score)))
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "auc_diff": auc_diff,
        "se_diff": se_diff,
        "z_score": z_score,
        "p_value": p_value,
    }


def delong_compare_models(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    mask: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Run paired DeLong tests across all 5 target pathologies."""
    results: dict[str, dict[str, float]] = {}
    for idx, pathology in enumerate(TARGET_PATHOLOGIES):
        col_mask = mask[:, idx] > 0.0
        results[pathology] = delong_roc_test(
            y_true[col_mask, idx],
            probs_a[col_mask, idx],
            probs_b[col_mask, idx],
        )
    return results


def patient_clustered_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    patient_ids: list[str] | np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 95% CIs via patient-clustered bootstrap resampling."""
    pids = np.asarray(patient_ids)
    unique_pids, inverse = np.unique(pids, return_inverse=True)
    n_patients = len(unique_pids)
    patient_rows: list[np.ndarray] = [
        np.flatnonzero(inverse == i) for i in range(n_patients)
    ]

    rng = np.random.default_rng(seed)
    auroc_samples: dict[str, list[float]] = {p: [] for p in TARGET_PATHOLOGIES}
    prauc_samples: dict[str, list[float]] = {p: [] for p in TARGET_PATHOLOGIES}
    macro_auroc_samples: list[float] = []
    macro_prauc_samples: list[float] = []

    for _ in range(n_bootstrap):
        sampled_patients = rng.integers(0, n_patients, size=n_patients)
        row_indices = np.concatenate([patient_rows[p_i] for p_i in sampled_patients])

        yt_b = y_true[row_indices]
        yp_b = y_prob[row_indices]
        mk_b = mask[row_indices]

        iter_aurocs: list[float] = []
        iter_praucs: list[float] = []
        for idx, pathology in enumerate(TARGET_PATHOLOGIES):
            col_mask = mk_b[:, idx] > 0.0
            yt_col = (yt_b[col_mask, idx] >= 0.5).astype(np.int64)
            yp_col = yp_b[col_mask, idx]
            if yt_col.size == 0 or len(np.unique(yt_col)) < 2:
                continue
            auc_val = float(roc_auc_score(yt_col, yp_col))
            ap_val = float(average_precision_score(yt_col, yp_col))
            auroc_samples[pathology].append(auc_val)
            prauc_samples[pathology].append(ap_val)
            iter_aurocs.append(auc_val)
            iter_praucs.append(ap_val)

        if iter_aurocs:
            macro_auroc_samples.append(float(np.mean(iter_aurocs)))
        if iter_praucs:
            macro_prauc_samples.append(float(np.mean(iter_praucs)))

    def _ci(vals: list[float]) -> list[float] | None:
        if len(vals) < 10:
            return None
        low, high = np.percentile(vals, [2.5, 97.5])
        return [float(low), float(high)]

    return {
        "n_bootstrap": n_bootstrap,
        "macro_auroc_ci95": _ci(macro_auroc_samples),
        "macro_prauc_ci95": _ci(macro_prauc_samples),
        "per_class": {
            p: {
                "auroc_ci95": _ci(auroc_samples[p]),
                "prauc_ci95": _ci(prauc_samples[p]),
            }
            for p in TARGET_PATHOLOGIES
        },
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    thresholds: dict[str, float],
    patient_ids: list[str] | np.ndarray | None = None,
    *,
    n_bootstrap: int = 1000,
    ece_bins: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute comprehensive thesis metrics, curves, calibration stats, and bootstrap CIs."""
    per_class: dict[str, dict[str, Any]] = {}
    roc_curves: dict[str, dict[str, list[float]]] = {}
    pr_curves: dict[str, dict[str, list[float]]] = {}

    aurocs: list[float] = []
    praucs: list[float] = []
    f1s: list[float] = []
    sensitivities: list[float] = []
    specificities: list[float] = []

    for idx, pathology in enumerate(TARGET_PATHOLOGIES):
        col_mask = mask[:, idx] > 0.0
        yt = (y_true[col_mask, idx] >= 0.5).astype(np.int64)
        yp = y_prob[col_mask, idx]
        thr = float(thresholds.get(pathology, 0.5))

        if yt.size == 0 or len(np.unique(yt)) < 2:
            per_class[pathology] = {
                "n_samples": int(yt.size),
                "n_positive": int(np.sum(yt)),
                "threshold": thr,
                "auroc": None,
                "pr_auc": None,
                "f1": None,
                "sensitivity": None,
                "specificity": None,
                "ppv": None,
                "npv": None,
            }
            continue

        auroc = float(roc_auc_score(yt, yp))
        pr_auc = float(average_precision_score(yt, yp))
        y_pred = (yp >= thr).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(yt, y_pred, labels=[0, 1]).ravel()

        sens = float(tp / max(tp + fn, 1))
        spec = float(tn / max(tn + fp, 1))
        ppv = float(tp / max(tp + fp, 1))
        npv = float(tn / max(tn + fn, 1))
        f1 = float((2.0 * tp) / max(2 * tp + fp + fn, 1))

        per_class[pathology] = {
            "n_samples": int(yt.size),
            "n_positive": int(np.sum(yt)),
            "threshold": thr,
            "auroc": auroc,
            "pr_auc": pr_auc,
            "f1": f1,
            "sensitivity": sens,
            "specificity": spec,
            "ppv": ppv,
            "npv": npv,
        }
        aurocs.append(auroc)
        praucs.append(pr_auc)
        f1s.append(f1)
        sensitivities.append(sens)
        specificities.append(spec)

        fpr_arr, tpr_arr, _ = roc_curve(yt, yp)
        prec_arr, rec_arr, _ = precision_recall_curve(yt, yp)
        roc_curves[pathology] = {"fpr": fpr_arr.tolist(), "tpr": tpr_arr.tolist()}
        pr_curves[pathology] = {"precision": prec_arr.tolist(), "recall": rec_arr.tolist()}

    cal_stats = compute_calibration_metrics(y_true, y_prob, mask, n_bins=ece_bins)
    bootstrap_ci = (
        patient_clustered_bootstrap_ci(
            y_true, y_prob, mask, patient_ids, n_bootstrap=n_bootstrap, seed=seed
        )
        if patient_ids is not None and n_bootstrap > 0
        else None
    )

    return {
        "macro_auroc": float(np.mean(aurocs)) if aurocs else None,
        "macro_pr_auc": float(np.mean(praucs)) if praucs else None,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "macro_sensitivity": float(np.mean(sensitivities)) if sensitivities else None,
        "macro_specificity": float(np.mean(specificities)) if specificities else None,
        "calibration": cal_stats,
        "per_class": per_class,
        "bootstrap_ci": bootstrap_ci,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
    }


def evaluate_by_subgroup(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    subgroup_col: str,
) -> dict[str, dict[str, float | None]]:
    """Evaluate Macro AUROC across metadata subgroups (e.g. Sex, AP/PA, Age bucket)."""
    if subgroup_col not in df.columns:
        return {}

    summary: dict[str, dict[str, float | None]] = {}
    groups = df[subgroup_col].fillna("Unknown").astype(str)
    for group_name in sorted(groups.unique()):
        idx_rows = (groups == group_name).to_numpy()
        aurocs: list[float] = []
        for c_idx in range(len(TARGET_PATHOLOGIES)):
            valid = idx_rows & (mask[:, c_idx] > 0.0)
            yt = (y_true[valid, c_idx] >= 0.5).astype(np.int64)
            yp = y_prob[valid, c_idx]
            if yt.size > 0 and len(np.unique(yt)) >= 2:
                aurocs.append(float(roc_auc_score(yt, yp)))
        summary[group_name] = {
            "n_images": int(np.sum(idx_rows)),
            "macro_auroc": float(np.mean(aurocs)) if aurocs else None,
        }
    return summary
