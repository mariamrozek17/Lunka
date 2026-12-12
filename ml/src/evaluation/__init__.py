"""Model calibration, thresholding, statistical benchmarking, and thesis plotting."""

from ml.src.evaluation.calibration import (
    apply_platt_scaling,
    compute_brier_score,
    compute_calibration_metrics,
    compute_ece,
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

__all__ = [
    "apply_platt_scaling",
    "compute_brier_score",
    "compute_calibration_metrics",
    "compute_ece",
    "delong_compare_models",
    "delong_roc_test",
    "evaluate_by_subgroup",
    "evaluate_predictions",
    "find_f1_optimal_thresholds",
    "find_youden_j_thresholds",
    "fit_platt_scaling",
    "load_calibration_artifacts",
    "patient_clustered_bootstrap_ci",
    "plot_gradcam_comparison_grid",
    "plot_pr_curves",
    "plot_reliability_diagrams",
    "plot_roc_curves",
    "save_calibration_artifacts",
    "sigmoid_np",
]
