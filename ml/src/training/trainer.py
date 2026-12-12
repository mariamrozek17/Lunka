"""Two-stage AMP training pipeline with MLflow tracking and deterministic checkpointing."""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from ml.src.datasets.chexpert_dataset import (
    CheXpertDataset,
    UncertaintyPolicy,
    compute_pos_weights,
)
from ml.src.datasets.transforms import build_eval_transforms, build_train_transforms
from ml.src.models.factory import (
    build_discriminative_param_groups,
    build_model,
    get_classifier_parameters,
    set_backbone_trainable,
)
from ml.src.models.registry_specs import TARGET_PATHOLOGIES
from ml.src.training.losses import MaskedBCEWithLogitsLoss
from ml.src.utils.reproducibility import (
    DEFAULT_SEED,
    get_hardware_summary,
    resolve_device,
    seed_everything,
)


@dataclass
class TrainConfig:
    """Configuration for two-stage CheXpert model training."""

    model_id: str = "densenet121_chexpert"
    seed: int = DEFAULT_SEED
    pretrained: bool = True

    # Data & preprocessing
    data_root: str = "ml/data/raw/CheXpert-v1.0-small"
    splits_dir: str = "ml/data/splits"
    image_size: int = 224
    use_clahe: bool = False
    uncertainty_policy: UncertaintyPolicy = "class_specific_lsr"
    pos_weight_min: float = 1.0
    pos_weight_max: float = 10.0

    # Optimization & schedule
    epochs: int = 12
    stage1_epochs: int = 1
    batch_size: int = 64
    grad_accum_steps: int = 1
    lr_stage1_head: float = 1e-3
    lr_backbone: float = 1e-4
    lr_head: float = 5e-4
    weight_decay: float = 1e-2
    warmup_fraction: float = 0.05
    min_lr: float = 1e-6
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 4

    # DataLoader (Windows spawn default = 4; up to 6 on Linux/WSL2)
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2

    # Mixed precision
    use_amp: bool = True
    amp_dtype: str = "bfloat16"

    # Tracking & outputs
    checkpoint_dir: str = "ml/artifacts/checkpoints"
    mlflow_tracking_uri: str = "sqlite:///ml/mlruns/mlflow.db"
    mlflow_artifact_dir: str = "ml/mlruns/artifacts"
    mlflow_experiment_name: str = "lunka-chexpert-baseline"

    # Optional fast smoke-test limits
    max_train_batches: int | None = None
    max_val_batches: int | None = None


def load_train_config(yaml_path: str | Path) -> TrainConfig:
    """Load TrainConfig from a YAML file."""
    with Path(yaml_path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return TrainConfig(**raw)


def resolve_mlflow_tracking_uri(uri: str) -> str:
    """Normalize local sqlite:/// tracking URIs to absolute POSIX paths and create parent dirs."""
    prefix = "sqlite:///"
    if not uri.startswith(prefix):
        return uri
    raw_path = Path(uri[len(prefix) :])
    abs_path = raw_path.resolve() if not raw_path.is_absolute() else raw_path
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{abs_path.as_posix()}"


def compute_multilabel_auroc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
) -> tuple[dict[str, float], float]:
    """Compute per-class and macro AUROC over valid unmasked entries."""
    per_class: dict[str, float] = {}
    valid_scores: list[float] = []

    for idx, pathology in enumerate(TARGET_PATHOLOGIES):
        col_mask = mask[:, idx] > 0.0
        yt = (y_true[col_mask, idx] >= 0.5).astype(np.int64)
        yp = y_prob[col_mask, idx]
        if yt.size == 0 or len(np.unique(yt)) < 2:
            per_class[pathology] = float("nan")
            continue
        score = float(roc_auc_score(yt, yp))
        per_class[pathology] = score
        valid_scores.append(score)

    macro = float(np.mean(valid_scores)) if valid_scores else float("nan")
    return per_class, macro


def _build_cosine_warmup_lambda(
    total_steps: int,
    warmup_fraction: float,
    min_lr_ratio: float,
) -> Any:
    warmup_steps = max(1, int(round(total_steps * warmup_fraction)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


class Trainer:
    """Two-stage mixed-precision trainer for CheXpert multi-label models."""

    def __init__(self, config: TrainConfig, *, device_str: str = "auto") -> None:
        self.config = config
        seed_everything(config.seed)
        self.device = resolve_device(device_str)
        self.hardware = get_hardware_summary()

    def _build_dataloaders(self) -> tuple[DataLoader[Any], DataLoader[Any], torch.Tensor]:
        splits_dir = Path(self.config.splits_dir)
        train_csv = splits_dir / "train_split.csv"
        val_csv = splits_dir / "val_split.csv"

        train_ds = CheXpertDataset(
            csv_path=train_csv,
            data_root=self.config.data_root,
            transform=build_train_transforms(
                image_size=self.config.image_size,
                use_clahe=self.config.use_clahe,
            ),
            uncertainty_policy=self.config.uncertainty_policy,
            is_eval=False,
            model_mode="timm",
            image_size=self.config.image_size,
        )
        val_ds = CheXpertDataset(
            csv_path=val_csv,
            data_root=self.config.data_root,
            transform=build_eval_transforms(
                image_size=self.config.image_size,
                use_clahe=self.config.use_clahe,
            ),
            uncertainty_policy=self.config.uncertainty_policy,
            is_eval=True,
            model_mode="timm",
            image_size=self.config.image_size,
        )

        pos_weight = compute_pos_weights(
            train_ds.targets,
            train_ds.masks,
            min_weight=self.config.pos_weight_min,
            max_weight=self.config.pos_weight_max,
        )

        loader_common: dict[str, Any] = {
            "batch_size": self.config.batch_size,
            "num_workers": self.config.num_workers,
            "pin_memory": self.config.pin_memory and self.device.type == "cuda",
        }
        if self.config.num_workers > 0:
            loader_common["persistent_workers"] = self.config.persistent_workers
            loader_common["prefetch_factor"] = self.config.prefetch_factor

        train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_common)
        val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_common)
        return train_loader, val_loader, pos_weight

    def _setup_amp(self) -> tuple[bool, torch.dtype | None, torch.amp.GradScaler | None]:
        if not self.config.use_amp or self.device.type != "cuda":
            return False, None, None

        requested = self.config.amp_dtype.lower().strip()
        if requested == "bfloat16" and bool(self.hardware.get("bf16_supported", False)):
            return True, torch.bfloat16, None
        scaler = torch.amp.GradScaler("cuda")
        return True, torch.float16, scaler

    def _autocast_ctx(self, enabled: bool, dtype: torch.dtype | None) -> Any:
        if not enabled or dtype is None:
            return nullcontext()
        return torch.amp.autocast(device_type=self.device.type, dtype=dtype)

    def _run_train_epoch(
        self,
        *,
        model: torch.nn.Module,
        loader: DataLoader[Any],
        criterion: MaskedBCEWithLogitsLoss,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        amp_enabled: bool,
        amp_dtype: torch.dtype | None,
        scaler: torch.amp.GradScaler | None,
    ) -> float:
        model.train()
        total_loss = 0.0
        num_batches = 0
        accum = max(1, self.config.grad_accum_steps)
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(loader):
            if (
                self.config.max_train_batches is not None
                and batch_idx >= self.config.max_train_batches
            ):
                break

            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)

            with self._autocast_ctx(amp_enabled, amp_dtype):
                logits = model(images)
                loss = criterion(logits, labels, mask) / float(accum)

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += float(loss.item()) * float(accum)
            num_batches += 1

            is_last_batch = (
                self.config.max_train_batches is not None
                and batch_idx + 1 >= self.config.max_train_batches
            ) or (batch_idx + 1 == len(loader))

            if (batch_idx + 1) % accum == 0 or is_last_batch:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=self.config.max_grad_norm,
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=self.config.max_grad_norm,
                    )
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

        return total_loss / float(max(1, num_batches))

    @torch.inference_mode()
    def _run_val_epoch(
        self,
        *,
        model: torch.nn.Module,
        loader: DataLoader[Any],
        criterion: MaskedBCEWithLogitsLoss,
        amp_enabled: bool,
        amp_dtype: torch.dtype | None,
    ) -> tuple[float, dict[str, float], float]:
        model.eval()
        total_loss = 0.0
        num_batches = 0
        all_probs: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        all_masks: list[np.ndarray] = []

        for batch_idx, batch in enumerate(loader):
            if (
                self.config.max_val_batches is not None
                and batch_idx >= self.config.max_val_batches
            ):
                break

            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)

            with self._autocast_ctx(amp_enabled, amp_dtype):
                logits = model(images)
                loss = criterion(logits, labels, mask)

            probs = torch.sigmoid(logits.float())
            total_loss += float(loss.item())
            num_batches += 1
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_masks.append(mask.cpu().numpy())

        y_prob = np.concatenate(all_probs, axis=0)
        y_true = np.concatenate(all_labels, axis=0)
        y_mask = np.concatenate(all_masks, axis=0)
        per_class_auroc, macro_auroc = compute_multilabel_auroc(y_true, y_prob, y_mask)
        return total_loss / float(max(1, num_batches)), per_class_auroc, macro_auroc

    def fit(self) -> dict[str, Any]:
        """Run two-stage training and persist best checkpoint + MLflow artifacts."""
        train_loader, val_loader, pos_weight = self._build_dataloaders()
        model = build_model(self.config.model_id, pretrained=self.config.pretrained).to(self.device)
        criterion = MaskedBCEWithLogitsLoss(pos_weight=pos_weight).to(self.device)
        amp_enabled, amp_dtype, scaler = self._setup_amp()

        ckpt_dir = Path(self.config.checkpoint_dir) / self.config.model_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt_path = ckpt_dir / "best.pt"
        summary_path = ckpt_dir / "training_summary.json"

        tracking_uri = resolve_mlflow_tracking_uri(self.config.mlflow_tracking_uri)
        artifact_dir = Path(self.config.mlflow_artifact_dir).resolve()
        artifact_dir.mkdir(parents=True, exist_ok=True)

        mlflow.set_tracking_uri(tracking_uri)
        if mlflow.get_experiment_by_name(self.config.mlflow_experiment_name) is None:
            mlflow.create_experiment(
                name=self.config.mlflow_experiment_name,
                artifact_location=artifact_dir.as_uri(),
            )
        mlflow.set_experiment(self.config.mlflow_experiment_name)

        stage1_epochs = min(self.config.stage1_epochs, self.config.epochs)
        stage2_epochs = max(0, self.config.epochs - stage1_epochs)
        effective_train_batches = (
            min(len(train_loader), self.config.max_train_batches)
            if self.config.max_train_batches is not None
            else len(train_loader)
        )
        steps_per_epoch = max(
            1, math.ceil(effective_train_batches / max(1, self.config.grad_accum_steps))
        )

        # Stage 1 optimizer (head only)
        set_backbone_trainable(model, trainable=False)
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            get_classifier_parameters(model),
            lr=self.config.lr_stage1_head,
            weight_decay=self.config.weight_decay,
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None

        best_val_auroc = -1.0
        best_epoch = 0
        epochs_without_improvement = 0
        peak_vram_mb = 0.0
        history: list[dict[str, Any]] = []

        run_name = f"{self.config.model_id}_seed{self.config.seed}"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    **asdict(self.config),
                    "device": str(self.device),
                    "amp_effective_dtype": str(amp_dtype) if amp_enabled else "none",
                    "pos_weight": [round(float(w), 4) for w in pos_weight.tolist()],
                }
            )

            for epoch in range(1, self.config.epochs + 1):
                if epoch == stage1_epochs + 1 and stage2_epochs > 0:
                    set_backbone_trainable(model, trainable=True)
                    param_groups = build_discriminative_param_groups(
                        model,
                        lr_backbone=self.config.lr_backbone,
                        lr_head=self.config.lr_head,
                        weight_decay=self.config.weight_decay,
                    )
                    optimizer = torch.optim.AdamW(param_groups)
                    total_stage2_steps = max(1, stage2_epochs * steps_per_epoch)
                    min_lr_ratio = self.config.min_lr / max(self.config.lr_head, 1e-12)
                    scheduler = torch.optim.lr_scheduler.LambdaLR(
                        optimizer,
                        lr_lambda=_build_cosine_warmup_lambda(
                            total_stage2_steps,
                            self.config.warmup_fraction,
                            min_lr_ratio,
                        ),
                    )

                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.device)

                t0 = time.perf_counter()
                train_loss = self._run_train_epoch(
                    model=model,
                    loader=train_loader,
                    criterion=criterion,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                    scaler=scaler,
                )
                val_loss, per_class_auroc, val_macro_auroc = self._run_val_epoch(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )
                epoch_time_s = time.perf_counter() - t0

                epoch_vram_mb = 0.0
                if self.device.type == "cuda":
                    epoch_vram_mb = float(
                        torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
                    )
                    peak_vram_mb = max(peak_vram_mb, epoch_vram_mb)

                metrics_to_log: dict[str, float] = {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "epoch_time_s": epoch_time_s,
                    "peak_vram_mb": epoch_vram_mb,
                }
                if not math.isnan(val_macro_auroc):
                    metrics_to_log["val_macro_auroc"] = val_macro_auroc
                for pathology, score in per_class_auroc.items():
                    if not math.isnan(score):
                        safe_key = pathology.lower().replace(" ", "_")
                        metrics_to_log[f"val_auroc_{safe_key}"] = score
                mlflow.log_metrics(metrics_to_log, step=epoch)

                history.append(
                    {
                        "epoch": epoch,
                        "stage": 1 if epoch <= stage1_epochs else 2,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_macro_auroc": None
                        if math.isnan(val_macro_auroc)
                        else val_macro_auroc,
                        "per_class_auroc": {
                            k: (None if math.isnan(v) else v)
                            for k, v in per_class_auroc.items()
                        },
                        "epoch_time_s": round(epoch_time_s, 3),
                        "peak_vram_mb": round(epoch_vram_mb, 2),
                    }
                )

                # Save deterministic best checkpoint (always persist epoch 1 if score is NaN).
                improved = (
                    not math.isnan(val_macro_auroc) and val_macro_auroc > best_val_auroc
                ) or not best_ckpt_path.exists()
                if improved:
                    if not math.isnan(val_macro_auroc):
                        best_val_auroc = val_macro_auroc
                    best_epoch = epoch
                    epochs_without_improvement = 0
                    torch.save(
                        {
                            "model_id": self.config.model_id,
                            "epoch": epoch,
                            "val_macro_auroc": best_val_auroc,
                            "target_pathologies": list(TARGET_PATHOLOGIES),
                            "model_state_dict": model.state_dict(),
                            "config": asdict(self.config),
                        },
                        best_ckpt_path,
                    )
                else:
                    epochs_without_improvement += 1

                if epochs_without_improvement >= self.config.early_stopping_patience:
                    break

            summary = {
                "run_id": run.info.run_id,
                "model_id": self.config.model_id,
                "device": str(self.device),
                "best_epoch": best_epoch,
                "best_val_macro_auroc": None if best_val_auroc < 0 else best_val_auroc,
                "best_checkpoint_path": str(best_ckpt_path),
                "peak_vram_mb": round(peak_vram_mb, 2),
                "epochs_completed": len(history),
                "history": history,
            }
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(best_ckpt_path), artifact_path="checkpoints")
            mlflow.log_artifact(str(summary_path), artifact_path="checkpoints")
            return summary
