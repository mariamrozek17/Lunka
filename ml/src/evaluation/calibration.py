"""Post-hoc Platt probability calibration, Youden thresholding, ECE, and Brier metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import precision_recall_curve, roc_curve

from ml.src.models.registry_specs import TARGET_PATHOLOGIES

FORBIDDEN_VAL_CALIBRATION_MODELS: frozenset[str] = frozenset({"xrv_densenet121_chex"})


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable elementwise logistic sigmoid."""
    x = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0.0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[neg])
    out[neg] = exp_x / (1.0 + exp_x)
    return out


def fit_platt_scaling(
    logits: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
    *,
    model_id: str | None = None,
) -> dict[str, dict[str, float]]:
    """Fit per-class monotonic Platt scaling p = sigmoid(a * z + b) minimizing BCE NLL.

    Enforces ``a >= 1e-4`` so per-class AUROC ranking is preserved identically.
    Raises ValueError if invoked for ``xrv_densenet121_chex`` to prevent val_split leakage.
    """
    if model_id is not None and model_id in FORBIDDEN_VAL_CALIBRATION_MODELS:
        raise ValueError(
            f"Zero-leakage policy forbids fitting Platt scaling on val_split for '{model_id}'."
        )

    params: dict[str, dict[str, float]] = {}
    for idx, pathology in enumerate(TARGET_PATHOLOGIES):
        col_mask = mask[:, idx] > 0.0
        z = np.asarray(logits[col_mask, idx], dtype=np.float64)
        y = (np.asarray(y_true[col_mask, idx], dtype=np.float64) >= 0.5).astype(np.float64)

        if z.size == 0 or len(np.unique(y)) < 2:
            params[pathology] = {"a": 1.0, "b": 0.0}
            continue

        def _nll(ab: np.ndarray, z_col: np.ndarray = z, y_col: np.ndarray = y) -> float:
            scaled = ab[0] * z_col + ab[1]
            # Exact log(1 + exp(s)) - y * s, numerically stable.
            return float(np.mean(np.logaddexp(0.0, scaled) - y_col * scaled))

        res = minimize(
            _nll,
            x0=np.array([1.0, 0.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(1e-4, None), (None, None)],
        )
        a_opt, b_opt = float(res.x[0]), float(res.x[1])
        params[pathology] = {"a": a_opt, "b": b_opt}

    return params


def apply_platt_scaling(
    logits: np.ndarray,
    platt_params: dict[str, dict[str, float]],
) -> np.ndarray:
    """Apply fitted per-class Platt scaling parameters to raw logits."""
    z = np.asarray(logits, dtype=np.float64)
    probs = np.empty_like(z, dtype=np.float64)
    for idx, pathology in enumerate(TARGET_PATHOLOGIES):
        p = platt_params.get(pathology, {"a": 1.0, "b": 0.0})
        probs[:, idx] = sigmoid_np(float(p["a"]) * z[:, idx] + float(p["b"]))
    return probs


def find_youden_j_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """Select per-class operating thresholds maximizing Youden's J = TPR - FPR."""
    thresholds: dict[str, float] = {}
    for idx, pathology in enumerate(TARGET_PATHOLOGIES):
        col_mask = mask[:, idx] > 0.0
        yt = (y_true[col_mask, idx] >= 0.5).astype(np.int64)
        yp = y_prob[col_mask, idx]

        if yt.size == 0 or len(np.unique(yt)) < 2:
            thresholds[pathology] = 0.5
            continue

        fpr, tpr, thr = roc_curve(yt, yp)
        finite_mask = np.isfinite(thr) & (thr > 0.0) & (thr < 1.0)
        if not np.any(finite_mask):
            thresholds[pathology] = 0.5
            continue

        j_scores = tpr[finite_mask] - fpr[finite_mask]
        best_idx = int(np.argmax(j_scores))
        thresholds[pathology] = float(np.clip(thr[finite_mask][best_idx], 1e-4, 1.0 - 1e-4))

    return thresholds


def find_f1_optimal_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """Select per-class operating thresholds maximizing binary F1 score."""
    thresholds: dict[str, float] = {}
    for idx, pathology in enumerate(TARGET_PATHOLOGIES):
        col_mask = mask[:, idx] > 0.0
        yt = (y_true[col_mask, idx] >= 0.5).astype(np.int64)
        yp = y_prob[col_mask, idx]

        if yt.size == 0 or len(np.unique(yt)) < 2:
            thresholds[pathology] = 0.5
            continue

        precision, recall, thr = precision_recall_curve(yt, yp)
        if thr.size == 0:
            thresholds[pathology] = 0.5
            continue

        p = precision[:-1]
        r = recall[:-1]
        denom = p + r
        f1 = np.where(denom > 0.0, 2.0 * p * r / np.maximum(denom, 1e-12), 0.0)
        best_idx = int(np.argmax(f1))
        thresholds[pathology] = float(np.clip(thr[best_idx], 1e-4, 1.0 - 1e-4))

    return thresholds


def compute_ece(
    y_true_1d: np.ndarray,
    y_prob_1d: np.ndarray,
    *,
    n_bins: int = 15,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error across equal-width probability bins."""
    yt = np.asarray(y_true_1d, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob_1d, dtype=np.float64), 0.0, 1.0)
    if yt.size == 0:
        return float("nan"), []

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_summary: list[dict[str, float]] = []
    n_total = float(yt.size)

    for b_idx in range(n_bins):
        low = float(bin_edges[b_idx])
        high = float(bin_edges[b_idx + 1])
        if b_idx == n_bins - 1:
            in_bin = (yp >= low) & (yp <= high)
        else:
            in_bin = (yp >= low) & (yp < high)

        count = int(np.sum(in_bin))
        if count == 0:
            bins_summary.append(
                {
                    "bin_low": low,
                    "bin_high": high,
                    "count": 0,
                    "avg_confidence": float((low + high) * 0.5),
                    "avg_accuracy": 0.0,
                }
            )
            continue

        avg_conf = float(np.mean(yp[in_bin]))
        avg_acc = float(np.mean(yt[in_bin]))
        ece += (float(count) / n_total) * abs(avg_acc - avg_conf)
        bins_summary.append(
            {
                "bin_low": low,
                "bin_high": high,
                "count": count,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
            }
        )

    return float(ece), bins_summary


def compute_brier_score(y_true_1d: np.ndarray, y_prob_1d: np.ndarray) -> float:
    """Compute mean squared probability error (Brier score)."""
    yt = np.asarray(y_true_1d, dtype=np.float64)
    yp = np.asarray(y_prob_1d, dtype=np.float64)
    if yt.size == 0:
        return float("nan")
    return float(np.mean((yp - yt) ** 2))


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    *,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute per-class and macro ECE, Brier score, and reliability bin coordinates."""
    per_class: dict[str, dict[str, Any]] = {}
    eces: list[float] = []
    briers: list[float] = []

    for idx, pathology in enumerate(TARGET_PATHOLOGIES):
        col_mask = mask[:, idx] > 0.0
        yt = (y_true[col_mask, idx] >= 0.5).astype(np.float64)
        yp = y_prob[col_mask, idx]
        ece, bins = compute_ece(yt, yp, n_bins=n_bins)
        brier = compute_brier_score(yt, yp)
        per_class[pathology] = {
            "ece": ece,
            "brier_score": brier,
            "reliability_bins": bins,
        }
        if not np.isnan(ece):
            eces.append(ece)
        if not np.isnan(brier):
            briers.append(brier)

    return {
        "macro_ece": float(np.mean(eces)) if eces else float("nan"),
        "macro_brier_score": float(np.mean(briers)) if briers else float("nan"),
        "per_class": per_class,
    }


def save_calibration_artifacts(payload: dict[str, Any], output_path: str | Path) -> Path:
    """Persist calibration and threshold JSON artifacts cleanly."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_calibration_artifacts(path: str | Path) -> dict[str, Any]:
    """Load calibration and threshold JSON artifacts."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
