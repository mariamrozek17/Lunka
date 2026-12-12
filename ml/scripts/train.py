"""CLI script to train a CheXpert classification model with optional GPU smoke-test mode."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.src.training.trainer import Trainer, load_train_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CheXpert multi-label neural network.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("ml/configs/densenet121_chexpert.yaml"),
        help="Path to YAML training configuration.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device selection.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-epoch, 4-train/2-val batch sanity check on GPU/DataLoader/MLflow.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Cap training and validation batches per epoch (overrides smoke-test default).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override DataLoader num_workers from YAML config.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable downloading/loading ImageNet pretrained weights.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_train_config(args.config)

    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.no_pretrained:
        cfg.pretrained = False

    if args.smoke_test:
        cfg.epochs = 1
        cfg.stage1_epochs = 1
        cfg.max_train_batches = 4 if args.max_batches is None else args.max_batches
        cfg.max_val_batches = 2 if args.max_batches is None else args.max_batches
    elif args.max_batches is not None:
        cfg.max_train_batches = args.max_batches
        cfg.max_val_batches = args.max_batches

    trainer = Trainer(cfg, device_str=args.device)
    summary = trainer.fit()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
