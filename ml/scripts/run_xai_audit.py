"""CLI script to run Grad-CAM++ Insertion/Deletion AUC and Adebayo sanity checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.src.datasets.chexpert_dataset import CheXpertDataset  # noqa: E402
from ml.src.datasets.transforms import build_eval_transforms  # noqa: E402
from ml.src.models.factory import build_model  # noqa: E402
from ml.src.models.registry_specs import MVP_MODEL_SPECS, get_model_spec  # noqa: E402
from ml.src.utils.reproducibility import resolve_device, seed_everything  # noqa: E402
from ml.src.xai.faithfulness import (  # noqa: E402
    compute_insertion_deletion_auc,
    run_adebayo_randomization_check,
)
from ml.src.xai.gradcam import GradCAMPlusPlusExplainer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run quantitative Grad-CAM++ faithfulness and Adebayo randomization audits."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        required=True,
        choices=sorted(MVP_MODEL_SPECS.keys()),
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=Path("ml/data/splits/gold_test_valid.csv"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("ml/data/raw/CheXpert-v1.0-small"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("ml/artifacts/xai_audit_results.json"),
    )
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(42)
    device = resolve_device(args.device)
    spec = get_model_spec(args.model_id)

    ckpt_path = args.checkpoint
    if ckpt_path is None and not spec.is_reference:
        ckpt_path = Path("ml/artifacts/checkpoints") / args.model_id / "best.pt"

    model = build_model(
        args.model_id,
        pretrained=not args.no_pretrained,
        checkpoint_path=ckpt_path if ckpt_path and ckpt_path.exists() else None,
    ).to(device)
    model.eval()

    model_mode = "xrv" if spec.source == "torchxrayvision" else "timm"
    ds = CheXpertDataset(
        csv_path=args.split_csv,
        data_root=args.data_root,
        transform=build_eval_transforms(224) if model_mode == "timm" else None,
        is_eval=True,
        model_mode=model_mode,
        image_size=224,
    )

    explainer = GradCAMPlusPlusExplainer(model, args.model_id)
    n_eval = min(len(ds), max(1, args.max_samples))
    records: list[dict[str, Any]] = []

    for idx in range(n_eval):
        item = ds[idx]
        x = item["image"].unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(x)
            top_class = int(torch.argmax(logits[0]).item())

        cam_map = explainer.generate_cam(x, top_class)
        faith = compute_insertion_deletion_auc(
            model, x, cam_map, top_class, steps=args.steps, device=device, seed=42 + idx
        )
        adebayo = run_adebayo_randomization_check(
            model, args.model_id, x, top_class, device=device, seed=42 + idx
        )
        records.append(
            {
                "sample_index": idx,
                "class_idx": top_class,
                "insertion_auc": faith["insertion_auc"],
                "deletion_auc": faith["deletion_auc"],
                "random_insertion_auc": faith["random_insertion_auc"],
                "random_deletion_auc": faith["random_deletion_auc"],
                **adebayo,
            }
        )

    summary = {
        "model_id": args.model_id,
        "num_samples": len(records),
        "mean_insertion_auc": float(np.mean([r["insertion_auc"] for r in records])),
        "mean_deletion_auc": float(np.mean([r["deletion_auc"] for r in records])),
        "mean_random_insertion_auc": float(np.mean([r["random_insertion_auc"] for r in records])),
        "mean_random_deletion_auc": float(np.mean([r["random_deletion_auc"] for r in records])),
        "mean_ssim_head_randomized": float(np.mean([r["ssim_head_randomized"] for r in records])),
        "mean_ssim_block_randomized": float(np.mean([r["ssim_block_randomized"] for r in records])),
        "samples": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved XAI audit report ({len(records)} samples) to: {args.output_json}")


if __name__ == "__main__":
    main()
