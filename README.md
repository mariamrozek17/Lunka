# LUNKA

LUNKA is a web application for chest X-ray analysis using neural networks (*"Aplikacja wspomagająca analizę obrazów RTG klatki piersiowej z wykorzystaniem sieci neuronowych"*), developed as an engineering thesis project. It pairs a FastAPI inference service with a Next.js viewer to classify frontal chest radiographs, calibrate class probabilities, and render Grad-CAM++ localization maps.

This software is a research and educational prototype and is not a certified medical diagnostic device.

## What It Does

- Performs multi-label classification across 5 CheXpert competition pathologies (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Pleural Effusion`).
- Serves two fine-tuned, calibrated backbones (`Swin-Tiny` and `DenseNet-121`) using Platt scaling and per-class Youden's J operating thresholds.
- Generates per-class 512x512 Grad-CAM++ RGBA overlays mapped onto 6+1 radiological zones alongside deterministic PL/EN findings summaries.
- Provides a single-screen PACS viewer with opacity control, `H` (heatmap toggle), `G` (6+1 zone grid), `1`-`5` (pathology selection) hotkeys, and PL/EN switching.
- Validates uploaded PNG/JPEG radiographs (file magic bytes, pixel dimensions, basic OOD checks) and processes images strictly in volatile RAM without writing uploads to disk.

## Benchmark Summary

Evaluation results on patient-disjoint CheXpert splits from [docs/thesis_results_summary.md](docs/thesis_results_summary.md):

| Model | Architecture | `internal_test` Macro AUROC (`N = 19,320`) | `gold_test_valid` Macro AUROC (`N = 202`) |
| :--- | :--- | :---: | :---: |
| `swin_tiny_chexpert` | Swin-Tiny (ViT) | `0.8229` | `0.8724` |
| `densenet121_chexpert` | DenseNet-121 (CNN) | `0.8173` | `0.8750` |
| `xrv_densenet121_chex` | TorchXRayVision (`XRV Ref`) | — | `0.8283` |

`Swin-Tiny` and `DenseNet-121` are served in the live web application, while `XRV Ref` is included in offline evaluation benchmarks in [docs/thesis_results_summary.md](docs/thesis_results_summary.md) (`internal_test` is omitted for `XRV Ref` because its public weights were pre-trained on CheXpert `train.csv`).

## Running Locally

### Prerequisites

- Python `3.11` with `uv`
- Node.js `20+` with `pnpm`
- Trained checkpoints placed in `ml/artifacts/checkpoints/densenet121_chexpert/best.pt` and `ml/artifacts/checkpoints/swin_tiny_chexpert/best.pt` (excluded from Git; raw CheXpert data and split CSVs are also excluded under the Stanford AIMI DUA)

Install dependencies and build the standalone frontend bundle once:

```powershell
uv sync --all-packages
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend run build
```

### Windows Quick Start

Run `start_lunka.bat` from the repository root:

```bat
start_lunka.bat
```

This launches FastAPI (`http://127.0.0.1:8000`) and the Next.js standalone server (`http://127.0.0.1:3000`), waits for `/api/v1/health`, and opens the workstation in your browser. Ready-to-upload test radiographs are located in [demo_samples/](demo_samples/README.md).

### Manual Start (Backend & Frontend)

Terminal 1 — FastAPI backend:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — Next.js frontend (standalone or development server):

```powershell
pnpm --dir frontend run start:standalone
# or for hot-reload development:
pnpm --dir frontend dev
```

To run both services in containers instead (with `ml/artifacts/` mounted read-only), use `docker compose up --build`.

## Repository Layout

- `backend/`: FastAPI REST API (`GET /api/v1/health`, `GET /api/v1/models`, `POST /api/v1/analyze`), in-memory image/OOD validation, per-model locked inference registry, and deterministic report generator.
- `frontend/`: Next.js App Router + TypeScript + Tailwind PACS workstation, Zod API schemas, Grad-CAM++ canvas overlay, and PL/EN localization.
- `ml/`: Patient-level CheXpert splitting, Albumentations transforms, `DenseNet-121` / `Swin-Tiny` training, Platt calibration, DeLong tests, Grad-CAM++ utilities, and faithfulness audits.
- `docs/`: Architecture specification (`PROJECT_DOCUMENTATION.md`), frozen benchmark tables (`thesis_results_summary.md`), and ROC/PR/reliability figures.
- `tests/`: Python unit, leakage, calibration, concurrency, and live-GPU smoke tests (`tests/ml/`, `tests/backend/`) plus Playwright E2E browser tests (`tests/e2e/`).

## Verification

```powershell
# Python unit, ML, and backend tests
.venv\Scripts\pytest.exe tests/ -q

# Python linter
.venv\Scripts\ruff.exe check ml backend tests

# Frontend typecheck, ESLint, and standalone production build
pnpm --dir frontend exec tsc --noEmit
pnpm --dir frontend run lint
pnpm --dir frontend run build

# Playwright E2E suite (auto-starts FastAPI and standalone Next.js)
pnpm --dir frontend run test:e2e
```
