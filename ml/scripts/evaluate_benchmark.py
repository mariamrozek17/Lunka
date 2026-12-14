"""CLI script to run zero-leakage calibration, benchmarking, DeLong tests, and plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.src.datasets.chexpert_dataset import CheXpertDataset  # noqa: E402
from ml.src.datasets.transforms import build_eval_transforms  # noqa: E402
from ml.src.evaluation.calibration import (  # noqa: E402
    apply_platt_scaling,
    compute_calibration_metrics,
    find_f1_optimal_thresholds,
    find_youden_j_thresholds,
    fit_platt_scaling,
    save_calibration_artifacts,
    sigmoid_np,
)
from ml.src.evaluation.metrics import (  # noqa: E402
    delong_compare_models,
    evaluate_predictions,
)
from ml.src.evaluation.plots import (  # noqa: E402
    plot_pr_curves,
    plot_reliability_diagrams,
    plot_roc_curves,
)
from ml.src.models.factory import XRVLogitAdapter, build_model  # noqa: E402
from ml.src.models.registry_specs import TARGET_PATHOLOGIES, get_model_spec  # noqa: E402
from ml.src.utils.reproducibility import resolve_device, seed_everything  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate registered models with zero-leakage Platt calibration and DeLong tests."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("ml/configs/eval_benchmark.yaml"),
        help="Path to benchmark configuration YAML.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated subset of model_ids to evaluate.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional batch limit per split for fast verification.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip saving PNG figures under docs/figures/.",
    )
    return parser.parse_args()


@torch.inference_mode()
def _collect_logits(
    model: torch.nn.Module,
    csv_path: Path,
    data_root: Path,
    *,
    model_mode: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    transform = build_eval_transforms(224) if model_mode == "timm" else None
    ds = CheXpertDataset(
        csv_path=csv_path,
        data_root=data_root,
        transform=transform,
        is_eval=True,
        model_mode="xrv" if model_mode == "xrv" else "timm",
        image_size=224,
    )
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    loader = DataLoader(ds, **loader_kwargs)
    model.eval().to(device)

    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    pids_list: list[str] = []

    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        imgs = batch["image"].to(device, non_blocking=True)
        out = model(imgs).float().cpu().numpy()
        logits_list.append(out)
        labels_list.append(batch["labels"].numpy())
        masks_list.append(batch["mask"].numpy())
        pids_list.extend(batch["patient_id"])

    return (
        np.concatenate(logits_list, axis=0),
        np.concatenate(labels_list, axis=0),
        np.concatenate(masks_list, axis=0),
        pids_list,
        ds.df.iloc[: len(pids_list)].reset_index(drop=True),
    )


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed_everything(int(cfg.get("seed", 42)))
    device = resolve_device(args.device)

    data_root = Path(cfg["data_root"])
    splits_dir = Path(cfg["splits_dir"])
    ckpt_dir = Path(cfg["checkpoint_dir"])
    artifacts_dir = Path(cfg["artifacts_dir"])
    figures_dir = Path(cfg["figures_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    batch_size = int(cfg.get("batch_size", 64))
    num_workers = int(cfg.get("num_workers", 4))
    n_bootstrap = int(cfg.get("n_bootstrap", 1000))
    ece_bins = int(cfg.get("ece_bins", 15))

    configured_models: dict[str, dict[str, Any]] = cfg["models"]
    selected_ids = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(configured_models.keys())
    )

    calibration_payload: dict[str, Any] = {"models": {}}
    benchmark_payload: dict[str, Any] = {
        "delong_power_note": (
            "internal_test_split.csv (~19.1k images) provides primary statistical power for "
            "paired DeLong tests; gold_test_valid.csv (N=202) serves as the radiologist-consensus "
            "clinical benchmark where DeLong tests are underpowered for small AUROC deltas."
        ),
        "internal_test": {"models": {}, "delong_tests": {}},
        "gold_test_valid": {"models": {}, "delong_tests": {}},
    }

    internal_probs: dict[str, np.ndarray] = {}
    internal_truth: tuple[np.ndarray, np.ndarray] | None = None
    gold_probs: dict[str, np.ndarray] = {}
    gold_truth: tuple[np.ndarray, np.ndarray] | None = None

    roc_internal: dict[str, Any] = {}
    pr_internal: dict[str, Any] = {}
    roc_gold: dict[str, Any] = {}
    pr_gold: dict[str, Any] = {}

    for model_id in selected_ids:
        spec = get_model_spec(model_id)
        model_cfg = configured_models[model_id]
        model_mode = "xrv" if spec.source == "torchxrayvision" else "timm"

        ckpt_path: Path | None = None
        if not spec.is_reference:
            ckpt_path = ckpt_dir / model_id / "best.pt"
            if not ckpt_path.exists():
                print(f"[SKIP] Missing checkpoint for custom model '{model_id}': {ckpt_path}")
                continue

        model = build_model(model_id, pretrained=True, checkpoint_path=ckpt_path)

        # Calibration & Threshold step (strictly isolated for xrv_densenet121_chex)
        if bool(model_cfg.get("fit_calibration_on_val", True)):
            val_logits, val_y, val_mask, _, _ = _collect_logits(
                model,
                splits_dir / "val_split.csv",
                data_root,
                model_mode=model_mode,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
                max_batches=args.max_batches,
            )
            platt_params = fit_platt_scaling(val_logits, val_y, val_mask, model_id=model_id)
            val_probs_cal = apply_platt_scaling(val_logits, platt_params)
            youden_thr = find_youden_j_thresholds(val_y, val_probs_cal, val_mask)
            f1_thr = find_f1_optimal_thresholds(val_y, val_probs_cal, val_mask)
            calibration_payload["models"][model_id] = {
                "calibration_method": "platt_scaling",
                "threshold_strategy": "youden_j",
                "platt_params": platt_params,
                "youden_thresholds": youden_thr,
                "f1_thresholds": f1_thr,
            }
            active_thresholds = youden_thr
        else:
            # xrv_densenet121_chex: NEVER fit on val_split.csv
            assert isinstance(model, XRVLogitAdapter)
            native_thr = {
                p: float(model.native_op_threshs[idx].item())
                for idx, p in enumerate(TARGET_PATHOLOGIES)
            }
            calibration_payload["models"][model_id] = {
                "calibration_method": "none_raw_sigmoid",
                "threshold_strategy": "xrv_native_op_threshs",
                "platt_params": None,
                "native_op_threshs": native_thr,
                "baseline_05_thresholds": {p: 0.5 for p in TARGET_PATHOLOGIES},
            }
            active_thresholds = native_thr

        # Evaluate on configured splits
        for split_key in model_cfg.get("eval_splits", []):
            if split_key == "internal_test" and model_id == "xrv_densenet121_chex":
                raise RuntimeError(
                    "Zero-leakage policy forbids evaluating xrv_densenet121_chex "
                    "on internal_test."
                )

            csv_name = (
                "internal_test_split.csv"
                if split_key == "internal_test"
                else "gold_test_valid.csv"
            )
            logits, y_true, mask, pids, _ = _collect_logits(
                model,
                splits_dir / csv_name,
                data_root,
                model_mode=model_mode,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
                max_batches=args.max_batches,
            )

            raw_probs = sigmoid_np(logits)
            platt_params = calibration_payload["models"][model_id].get("platt_params")
            probs = apply_platt_scaling(logits, platt_params) if platt_params else raw_probs

            eval_report = evaluate_predictions(
                y_true,
                probs,
                mask,
                active_thresholds,
                patient_ids=pids,
                n_bootstrap=n_bootstrap,
                ece_bins=ece_bins,
                seed=int(cfg.get("seed", 42)),
            )
            if platt_params is not None:
                eval_report["uncalibrated_calibration"] = compute_calibration_metrics(
                    y_true, raw_probs, mask, n_bins=ece_bins
                )
                if split_key == "internal_test" and not args.skip_plots:
                    plot_reliability_diagrams(
                        eval_report["uncalibrated_calibration"],
                        eval_report["calibration"],
                        spec.display_name,
                        figures_dir / f"reliability_{model_id}.png",
                    )

            roc_curves = eval_report.pop("roc_curves")
            pr_curves = eval_report.pop("pr_curves")
            benchmark_payload[split_key]["models"][model_id] = eval_report

            if split_key == "internal_test":
                internal_probs[model_id] = probs
                internal_truth = (y_true, mask)
                roc_internal[spec.display_name] = roc_curves
                pr_internal[spec.display_name] = pr_curves
            else:
                gold_probs[model_id] = probs
                gold_truth = (y_true, mask)
                roc_gold[spec.display_name] = roc_curves
                pr_gold[spec.display_name] = pr_curves

    # Paired DeLong comparisons
    if internal_truth is not None and "swin_tiny_chexpert" in internal_probs:
        y_int, m_int = internal_truth
        for baseline_id in ("densenet121_chexpert", "xrv_densenet121_mimic"):
            if baseline_id in internal_probs:
                key = f"swin_tiny_chexpert_vs_{baseline_id}"
                benchmark_payload["internal_test"]["delong_tests"][key] = delong_compare_models(
                    y_int, internal_probs["swin_tiny_chexpert"], internal_probs[baseline_id], m_int
                )

    if gold_truth is not None and "swin_tiny_chexpert" in gold_probs:
        y_g, m_g = gold_truth
        gold_baselines = (
            "densenet121_chexpert",
            "xrv_densenet121_chex",
            "xrv_densenet121_mimic",
        )
        for baseline_id in gold_baselines:
            if baseline_id in gold_probs:
                key = f"swin_tiny_chexpert_vs_{baseline_id}"
                benchmark_payload["gold_test_valid"]["delong_tests"][key] = delong_compare_models(
                    y_g, gold_probs["swin_tiny_chexpert"], gold_probs[baseline_id], m_g
                )

    if not args.skip_plots:
        if roc_internal:
            plot_roc_curves(
                roc_internal,
                figures_dir / "roc_internal_test.png",
                title="ROC — Internal Test Split",
            )
            plot_pr_curves(
                pr_internal,
                figures_dir / "pr_internal_test.png",
                title="PR — Internal Test Split",
            )
        if roc_gold:
            plot_roc_curves(
                roc_gold,
                figures_dir / "roc_gold_valid.png",
                title="ROC — Gold Valid Split",
            )
            plot_pr_curves(
                pr_gold,
                figures_dir / "pr_gold_valid.png",
                title="PR — Gold Valid Split",
            )

    cal_path = save_calibration_artifacts(
        calibration_payload, artifacts_dir / "calibration_and_thresholds.json"
    )
    bench_path = artifacts_dir / "benchmark_results.json"
    bench_path.write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")
    print(f"Saved calibration artifacts: {cal_path}")
    print(f"Saved benchmark results: {bench_path}")


if __name__ == "__main__":
    main()
