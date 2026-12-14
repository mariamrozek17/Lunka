# LUNKA — Chest X-Ray Neural Network PACS Analysis Workstation

> **MANDATORY RESEARCH & EDUCATIONAL DISCLAIMER:**  
> This software is an experimental academic research prototype developed for thesis evaluation. It is **NOT** a certified medical diagnostic device (not FDA-cleared or EU MDR CE-marked) and must **NEVER** be used for clinical triage, diagnosis, treatment selection, or patient care. Uploaded radiographs are processed strictly in volatile memory and are never persisted to disk.

---

## 1. Overview & Key Capabilities

**Lunka** is an end-to-end machine learning pipeline and full-stack web workstation designed to classify frontal chest radiographs across five core CheXpert pathologies (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Pleural Effusion`), calibrate confidence probabilities, and render spatial Grad-CAM++ explainability maps.

### Monochrome PACS Workstation Features (`frontend/`)
- **Calibrated Darkroom Lightbox (`#000000` Canvas):** Viewport-locked desktop split workstation (`lg:h-screen`) inspired by OHIF Viewer and Sectra PACS so the radiograph remains above the fold with zero scroll.
- **Multi-Backbone Switching:** Switch dynamically between fine-tuned **Swin-Tiny ViT** (`0.872` valid / `0.823` internal Macro AUROC), fine-tuned **DenseNet-121 CNN** (`0.875` valid / `0.817` internal Macro AUROC), and **TorchXRayVision CheXpert Reference** (`0.828` valid AUROC).
- **Real-Time Client-Side Grad-CAM++ Blending:** 512×512 geometry-aligned grayscale preview stacked with 512×512 transparent RGBA Grad-CAM++ overlays (`0%–100%` opacity slider, `H` heatmap toggle, `G` 6+1 radiological zone grid, `1`–`5` pathology hotkeys, and 4-corner DICOM telemetry HUD).
- **Unified Findings Matrix & XAI Readout:** Sorted 5-pathology bars with exact white operating-threshold ticks (`Platt + Youden's J` vs. `Raw Sigmoid + XRV Native`), non-blocking OOD quality warnings (`COLOR_IMAGE_DETECTED`, `SUSPECTED_NON_CXR_OOD`, `LOW_RESOLUTION`), and deterministic XAI-grounded clinical text output with disclaimer-preserving copy.
- **4-Layer Safety & Privacy Architecture:** Session consent modal (`sessionStorage`), non-dismissible regulatory top banner, `X-Medical-Disclaimer` HTTP response header + JSON payload enforcement, and in-memory multipart parsing (`MultiPartParser.spool_max_size` raised above the 15 MB upload ceiling).

---

## 2. System Architecture

```mermaid
flowchart LR
    UI["Next.js PACS Workstation<br/>(TypeScript + Tailwind + Zod)"] -->|"POST /api/v1/analyze<br/>multipart/form-data (<=15 MB)"| API["FastAPI Service<br/>(Disclaimer Middleware + In-Memory RAM Only)"]
    API --> VAL["Image Validator & OOD Checks<br/>(PNG/JPEG Magic Bytes + HSV/Entropy)"]
    VAL --> REG["Singleton ModelRegistry<br/>(Per-Model asyncio.Lock + ThreadPool)"]
    REG --> INF["PyTorch Inference + Calibration<br/>(Swin-Tiny / DenseNet-121 / XRV)"]
    REG --> CAM["Grad-CAM++ Engine<br/>(512x512 RGBA + 6-Zone Extraction)"]
    INF --> DESC["Deterministic XAI Template Engine"]
    CAM --> DESC
    DESC -->|"JSON + Base64 PNGs + Disclaimer"| UI
```

Detailed architectural design, ML methodology, statistical protocol, and thesis defense Q&A live in [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md) and [`docs/thesis_results_summary.md`](docs/thesis_results_summary.md).

---

## 3. Repository Layout

```text
c:\DEV\Lunka\
├── docs/
│   ├── PROJECT_DOCUMENTATION.md        # System architecture and ML design specification
│   ├── thesis_results_summary.md       # Copy-ready benchmark, calibration & XAI tables
│   └── figures/                        # Frozen ROC, PR, and reliability PNG figures
├── ml/                                 # CheXpert splitting, training, calibration, DeLong & XAI
├── backend/                            # FastAPI inference & Grad-CAM++ REST API + Dockerfile
├── frontend/                           # Next.js monochrome PACS workstation + Dockerfile
├── tests/
│   ├── ml/                             # Split leakage, transforms, calibration, DeLong & Grad-CAM++ tests
│   ├── backend/                        # Health/models, validation, OOD & 5-request concurrency tests
│   └── e2e/analyze_flow.spec.ts        # Playwright end-to-end clinical browser tests
├── docker-compose.yml                  # CPU-portable deployment profile
├── docker-compose.gpu.yml              # NVIDIA RTX GPU passthrough override
└── .env.example                        # Runtime configuration template
```

---

## 4. Dataset & Stanford AIMI DUA Compliance

The primary training/evaluation dataset is **`CheXpert-v1.0-small`** (`~11.5 GB`). Under the Stanford AIMI Research Use Agreement:
- Raw dataset files (`ml/data/raw/`), patient-level split CSVs (`ml/data/splits/*.csv`), and trained checkpoint weights (`ml/artifacts/checkpoints/**/*.pt`) are **gitignored** and must not be publicly redistributed.
- Split integrity is verified via tracked SHA-256 digests (`ml/data/splits/split_checksums.sha256`).
- The three local validation presets under `frontend/public/samples/` are intended strictly for local thesis demonstration and E2E testing (see [`frontend/public/samples/README.md`](frontend/public/samples/README.md) before publishing a public mirror).

---

## 5. Quick Start (Local Development)

### Prerequisites
- Python `3.11` with [`uv`](https://docs.astral.sh/uv/)
- Node.js `>= 20` with [`pnpm`](https://pnpm.io/)
- Frozen model checkpoints placed in `ml/artifacts/checkpoints/{densenet121_chexpert,swin_tiny_chexpert}/best.pt`

### Setup & Run

```powershell
# 1. Install Python workspace dependencies (with PyTorch CUDA 12.8 index)
uv sync --all-packages

# 2. Install Frontend dependencies
pnpm --dir frontend install --frozen-lockfile

# 3. Terminal 1 — Start FastAPI backend (http://localhost:8000)
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 4. Terminal 2 — Start Next.js PACS workstation (http://localhost:3000)
pnpm --dir frontend dev
```

*(On Linux/macOS, substitute `.venv/bin/python` for `.venv\Scripts\python.exe`.)*

---

## 6. Docker Deployment

Model weights and frozen calibration JSONs under `ml/artifacts/` are **mounted read-only** at runtime rather than baked into container images.

```powershell
# CPU-portable profile (http://localhost:3000 -> http://localhost:8000)
docker compose up --build -d

# NVIDIA GPU profile (RTX 3060 / CUDA hosts with NVIDIA Container Toolkit)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d

# Stop stack
docker compose down
```

---

## 7. Verification & Test Commands

```powershell
# Python ML + Backend unit & concurrency tests
.venv\Scripts\pytest.exe tests/ -q

# Python lint
.venv\Scripts\ruff.exe check ml backend tests

# Frontend typecheck, ESLint, and standalone production build
pnpm --dir frontend exec tsc --noEmit
pnpm --dir frontend run lint
pnpm --dir frontend run build

# Playwright end-to-end clinical browser suite (auto-launches backend + standalone frontend)
pnpm --dir frontend run test:e2e
```
