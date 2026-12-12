"""Unit and RTX 3060 bfloat16 smoke tests for model factory and two-stage trainer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from ml.src.datasets.chexpert_splits import (
    create_patient_stratified_splits,
    save_splits_with_checksums,
)
from ml.src.models.factory import (
    XRVLogitAdapter,
    build_model,
    get_classifier_parameters,
    set_backbone_trainable,
)
from ml.src.models.registry_specs import TARGET_PATHOLOGIES
from ml.src.training.trainer import TrainConfig, Trainer, load_train_config


def test_timm_and_xrv_model_factory_contracts() -> None:
    densenet = build_model("densenet121_chexpert", pretrained=False)
    swin = build_model("swin_tiny_chexpert", pretrained=False)
    xrv_model = build_model("xrv_densenet121_chex", pretrained=False)

    assert isinstance(xrv_model, XRVLogitAdapter)
    assert xrv_model.backbone.op_threshs is None
    assert xrv_model.backbone.apply_sigmoid is False
    assert xrv_model.native_op_threshs.shape == (5,)

    x_rgb = torch.randn(2, 3, 224, 224)
    x_gray = torch.randn(2, 1, 224, 224)
    assert densenet(x_rgb).shape == (2, 5)
    assert swin(x_rgb).shape == (2, 5)
    assert xrv_model(x_gray).shape == (2, 5)

    set_backbone_trainable(densenet, trainable=False)
    head_ids = {id(p) for p in get_classifier_parameters(densenet)}
    for param in densenet.parameters():
        if id(param) in head_ids:
            assert param.requires_grad is True
        else:
            assert param.requires_grad is False

    set_backbone_trainable(densenet, trainable=True)
    assert all(p.requires_grad for p in densenet.parameters())


def test_densenet_yaml_config_defaults() -> None:
    cfg = load_train_config(Path("ml/configs/densenet121_chexpert.yaml"))
    assert cfg.model_id == "densenet121_chexpert"
    assert cfg.num_workers == 4
    assert cfg.uncertainty_policy == "class_specific_lsr"
    assert cfg.amp_dtype == "bfloat16"


def test_two_stage_amp_training_smoke_on_synthetic_chexpert(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw" / "CheXpert-v1.0-small"
    splits_dir = tmp_path / "splits"
    ckpt_dir = tmp_path / "checkpoints"
    mlflow_db = tmp_path / "mlruns" / "mlflow.db"
    mlflow_artifacts = tmp_path / "mlruns" / "artifacts"

    rng = np.random.default_rng(42)

    def _make_rows(num_patients: int, offset: int, tag: str) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for idx in range(num_patients):
            pid = f"patient{offset + idx:05d}"
            rel_path = f"CheXpert-v1.0-small/{tag}/{pid}/study1/view1_frontal.jpg"
            img_path = tmp_path / "raw" / rel_path
            img_path.parent.mkdir(parents=True, exist_ok=True)
            arr = rng.integers(0, 256, size=(256, 300), dtype=np.uint8)
            Image.fromarray(arr, mode="L").save(img_path)

            row: dict[str, object] = {
                "Path": rel_path,
                "Frontal/Lateral": "Frontal",
                "AP/PA": "PA",
            }
            for c_idx, col in enumerate(TARGET_PATHOLOGIES):
                if tag == "valid":
                    row[col] = 1.0 if (idx + c_idx) % 2 == 0 else 0.0
                else:
                    row[col] = float(
                        rng.choice([0.0, 1.0, -1.0], p=[0.5, 0.35, 0.15])
                    )
            rows.append(row)
        return pd.DataFrame(rows)

    train_df = _make_rows(20, 1, "train")
    valid_df = _make_rows(4, 1000, "valid")
    splits = create_patient_stratified_splits(train_df, valid_df, seed=42)
    save_splits_with_checksums(splits, splits_dir)

    cfg = TrainConfig(
        model_id="densenet121_chexpert",
        seed=42,
        pretrained=False,
        data_root=str(raw_dir),
        splits_dir=str(splits_dir),
        epochs=2,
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
        mlflow_experiment_name="smoke-test-exp",
        max_train_batches=2,
        max_val_batches=2,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        pytest.skip("CUDA device not available for RTX 3060 smoke test.")

    summary = Trainer(cfg, device_str=device).fit()
    best_ckpt = ckpt_dir / "densenet121_chexpert" / "best.pt"
    summary_file = ckpt_dir / "densenet121_chexpert" / "training_summary.json"

    assert best_ckpt.exists()
    assert summary_file.exists()
    assert summary["epochs_completed"] == 2
    assert summary["peak_vram_mb"] > 0.0
    assert mlflow_db.exists()

    parsed_summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert parsed_summary["run_id"] == summary["run_id"]

    # Confirm deterministic best.pt reloads cleanly into build_model.
    reloaded = build_model(
        "densenet121_chexpert",
        pretrained=False,
        checkpoint_path=best_ckpt,
    )
    reloaded.eval()
    with torch.inference_mode():
        out = reloaded(torch.randn(1, 3, 224, 224))
    assert out.shape == (1, 5)
    assert torch.isfinite(out).all()
