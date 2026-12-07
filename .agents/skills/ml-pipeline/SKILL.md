---
name: ml-pipeline
description: >-
  Use this skill when building or verifying the CheXpert dataset pipeline, patient-level
  splits, image transforms, DenseNet-121 / Swin-Tiny training, TorchXRayVision benchmarking,
  Platt calibration, or statistical evaluation under ml/.
---

# ML Pipeline Runbook (MVP Scope Locked)

Follow [PROJECT_DOCUMENTATION.md](../../../docs/PROJECT_DOCUMENTATION.md) Sections 2, 3, and 9 strictly.

## Scope & Environment Guardrails

- **Strict MVP Scope Lock (Phases 0–5):** Train/evaluate **only** `densenet121_chexpert` (`timm`: `densenet121.ra_in1k`) and `swin_tiny_chexpert` (`timm`: `swin_tiny_patch4_window7_224.ms_in22k_ft_in1k`), benchmarked against `xrv_densenet121_chex` and `xrv_densenet121_mimic`. **Do NOT** implement `ConvNeXt-Tiny`, DICOM `.dcm` parsing, or `320x320` ablations unless requested post-Phase 5.
- **Stack:** Python `3.11.x` + `uv`, `torch >=2.6,<2.16` (CUDA `12.4+`), `timm ~1.0.31`, `torchxrayvision ~1.5.7`, `albumentations==2.0.8`, `iterative-stratification`, `scikit-learn`, `scipy`, `mlflow` (local `ml/mlruns/`).
- **Hardware & DataLoader Defaults:** Target RTX 3060 12 GB (`bfloat16` AMP via `torch.amp.autocast("cuda", dtype=torch.bfloat16)`). Set `num_workers: 4` by default in YAML configs for Windows (`spawn` multiprocessing; up to `6` on Linux/WSL2), `pin_memory: true`, `persistent_workers: true`, `prefetch_factor: 2`.
- **Effective Batch Size = 64:** `DenseNet-121` (`batch_size=64, grad_accum=1`); `Swin-Tiny` (`batch_size=32, grad_accum=2`; 8 GB fallback `16x4`).

## Dataset, Splits & Transforms

1. **Pathologies (fixed order `0..4`):** `["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]`.
2. **Zero-Leakage Splitting (`ml/data/splits/`):**
   - Filter `CheXpert-v1.0-small` strictly to `Frontal/Lateral == "Frontal"`.
   - Extract `patient_id` via `patient\d+` from `Path`. Partition `train.csv` by patient (`seed=42`) using multi-label grouped stratification into **80% `train_split.csv`**, **10% `val_split.csv`**, **10% `internal_test_split.csv`**.
   - Keep Stanford's official `valid.csv` (Frontal only, 202 images / 200 patients) untouched as `gold_test_valid.csv`.
   - Freeze manifests + `split_checksums.sha256` and assert all patient sets are strictly disjoint.
3. **Uncertainty (`-1`) & Imbalance (`class_specific_lsr`):**
   - Blank (`NaN`) -> `0.0`; `Atelectasis`, `Edema`, `Pleural Effusion` (`-1` -> `0.80`); `Consolidation`, `Cardiomegaly` (`-1` -> `0.15`).
   - Compute `pos_weight = N_neg / max(N_pos, 1)` on `train_split.csv` only, clamped to `[1.0, 10.0]` for `BCEWithLogitsLoss`.
4. **Transforms:**
   - Custom `timm`: `LongestMaxSize(224)` + `PadIfNeeded(224, 224, border_mode=CONSTANT, fill=0)` + ImageNet norm (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`).
   - Train-only augs: mild `Affine(scale=(0.92, 1.08), translate=(-0.05, 0.05), rotate=(-10, 10))`, `RandomBrightnessContrast(0.15, 0.15)`, `GaussNoise(0.01..0.03)`.
   - **FORBIDDEN:** `VerticalFlip`, `HorizontalFlip`, aggressive `RandomResizedCrop(scale < 0.85)`, color inversion.
   - `TorchXRayVision` adapter: grayscale `[1, 224, 224]`, `xrv.datasets.normalize(img, 255)` (`[-1024, 1024]`), `XRayCenterCrop()` + `XRayResizer(224)`.

## Training, Calibration & Leakage-Free Benchmarking

- **Two-Stage Fine-Tuning:** Stage 1 (Epoch 1): frozen backbone, head `lr=1e-3`. Stage 2 (Epochs 2–12): `AdamW` + 5% linear warmup + `CosineAnnealingLR(eta_min=1e-6)`, `max_norm=1.0`; DenseNet (`1e-4` / `5e-4`, `wd=1e-2`), Swin (`5e-5` / `3e-4`, `wd=5e-2`, `drop_path_rate=0.2`). Early stop on `val_split` Macro AUROC (`patience=4`).
- **XRV Adapter Rules:** Map `"Pleural Effusion" -> "Effusion"` dynamically via `model.pathologies.index(...)`. Always set **`model.op_threshs = None`** and **`model.apply_sigmoid = False`** to extract pure raw logits.
- **Zero-Leakage Calibration & Evaluation Split Rules:**
  - Fit per-class **Platt scaling** + **Youden's J** thresholds on `val_split.csv` **ONLY** for `densenet121_chexpert`, `swin_tiny_chexpert`, and zero-shot `xrv_densenet121_mimic`.
  - **`xrv_densenet121_chex` MUST NEVER touch `val_split.csv` or `internal_test_split.csv`** (pre-trained on Stanford `train.csv`). Evaluate it solely on `gold_test_valid.csv` via pure `sigmoid(raw_logits)` (AUROC/PR-AUC/ECE/Brier) and XRV's native published `op_threshs` (plus `0.50` baseline).
  - Run primary paired **DeLong tests** + 1,000-iteration patient-clustered bootstrap 95% CIs on **`internal_test_split.csv`** (~19.1k images); report `gold_test_valid.csv` (`N=202`) DeLong p-values as supplementary clinical-consensus evidence (underpowered for small deltas).

## Verification

- `uv run pytest tests/ml/ -q` (disjoint splits, `[B, 3, 224, 224]` shapes, no forbidden flips).
- Confirm `ml/artifacts/calibration_and_thresholds.json` and `ml/artifacts/benchmark_results.json` export cleanly and baseline DenseNet-121 achieves Macro AUROC >= `0.85` on `gold_test_valid.csv` (>= `0.82` on `internal_test_split.csv`).
