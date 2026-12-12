"""Thesis-ready Matplotlib visualization helpers for ROC, PR, calibration, and XAI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.src.models.registry_specs import TARGET_PATHOLOGIES


def plot_roc_curves(
    roc_by_model: dict[str, dict[str, dict[str, list[float]]]],
    output_path: str | Path,
    *,
    title: str = "Per-Pathology ROC Curves",
) -> Path:
    """Plot 5-panel per-pathology ROC comparison across evaluated models."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.4), dpi=300)
    for idx, pathology in enumerate(TARGET_PATHOLOGIES):
        ax = axes[idx]
        for model_label, curves in roc_by_model.items():
            if pathology not in curves:
                continue
            fpr = curves[pathology]["fpr"]
            tpr = curves[pathology]["tpr"]
            ax.plot(fpr, tpr, linewidth=1.8, label=model_label)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0)
        ax.set_title(pathology, fontsize=10)
        ax.set_xlabel("False Positive Rate")
        if idx == 0:
            ax.set_ylabel("True Positive Rate")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="lower right")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pr_curves(
    pr_by_model: dict[str, dict[str, dict[str, list[float]]]],
    output_path: str | Path,
    *,
    title: str = "Per-Pathology Precision-Recall Curves",
) -> Path:
    """Plot 5-panel per-pathology Precision-Recall comparison across evaluated models."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.4), dpi=300)
    for idx, pathology in enumerate(TARGET_PATHOLOGIES):
        ax = axes[idx]
        for model_label, curves in pr_by_model.items():
            if pathology not in curves:
                continue
            recall = curves[pathology]["recall"]
            precision = curves[pathology]["precision"]
            ax.plot(recall, precision, linewidth=1.8, label=model_label)
        ax.set_title(pathology, fontsize=10)
        ax.set_xlabel("Recall")
        if idx == 0:
            ax.set_ylabel("Precision")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="lower left")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_reliability_diagrams(
    cal_before: dict[str, Any],
    cal_after: dict[str, Any],
    model_label: str,
    output_path: str | Path,
) -> Path:
    """Plot pre- vs. post-Platt calibration reliability diagrams per pathology."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.4), dpi=300)
    for idx, pathology in enumerate(TARGET_PATHOLOGIES):
        ax = axes[idx]
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")

        for tag, stats, color in (
            ("Uncalibrated", cal_before, "#ef4444"),
            ("Platt Calibrated", cal_after, "#22c55e"),
        ):
            p_stats = stats["per_class"][pathology]
            bins = [b for b in p_stats["reliability_bins"] if b["count"] > 0]
            if bins:
                xs = [b["avg_confidence"] for b in bins]
                ys = [b["avg_accuracy"] for b in bins]
                ece_val = p_stats["ece"]
                ax.plot(
                    xs,
                    ys,
                    marker="o",
                    markersize=3.5,
                    color=color,
                    label=f"{tag} (ECE={ece_val:.3f})",
                )

        ax.set_title(pathology, fontsize=10)
        ax.set_xlabel("Mean Predicted Confidence")
        if idx == 0:
            ax.set_ylabel("Empirical Positive Fraction")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper left")

    fig.suptitle(f"Reliability Diagrams — {model_label}", fontsize=12)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_gradcam_comparison_grid(
    base_rgb: np.ndarray,
    overlays_by_model: dict[str, np.ndarray],
    pathology: str,
    output_path: str | Path,
) -> Path:
    """Plot Original radiograph alongside Grad-CAM++ RGBA overlays for multiple models."""
    n_cols = 1 + len(overlays_by_model)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.2 * n_cols, 4.5), dpi=300)
    if n_cols == 1:
        axes = [axes]

    axes[0].imshow(base_rgb)
    axes[0].set_title("Original CXR", fontsize=10)
    axes[0].axis("off")

    for col_idx, (model_label, rgba_overlay) in enumerate(overlays_by_model.items(), start=1):
        ax = axes[col_idx]
        ax.imshow(base_rgb)
        ax.imshow(rgba_overlay)
        ax.set_title(model_label, fontsize=10)
        ax.axis("off")

    fig.suptitle(f"Grad-CAM++ Model Comparison — {pathology}", fontsize=12)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
