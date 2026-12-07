---
name: fastapi-inference
description: >-
  Use this skill when implementing or testing the FastAPI backend under backend/,
  including image validation, OOD heuristics, singleton ModelRegistry concurrency,
  calibration dispatch, deterministic description generation, and REST schemas.
---

# FastAPI Inference & API Runbook (MVP Scope Locked)

Follow [PROJECT_DOCUMENTATION.md](../../../docs/PROJECT_DOCUMENTATION.md) Sections 1.4, 4.2, 5, and 6 strictly.

## Strict MVP Scope Lock

- Expose **ONLY**: `GET /api/v1/health`, `GET /api/v1/models`, and `POST /api/v1/analyze`.
- Accept **ONLY `PNG` and `JPEG`** uploads; keep `description_mode` locked to `"template"` (`DeterministicTemplateGenerator`).
- **Do NOT** implement `/api/v1/compare`, DICOM `.dcm` parsing (`pydicom`), `hybrid_llm` adapters, or `ConvNeXt-Tiny` during Phases 0–5.

## Core Architecture & Safety Rules

1. **4-Layer Non-Diagnostic Enforcement:**
   - Middleware attaches `X-Medical-Disclaimer: RESEARCH-AND-EDUCATIONAL-USE-ONLY` on all `/api/v1/*` responses (including error responses).
   - Every `/models` and `/analyze` JSON payload embeds the mandatory `disclaimer` object (`RESEARCH_AND_EDUCATIONAL_ONLY`).
   - Process uploaded image bytes **strictly in memory** (never write user uploads to disk).
2. **Input Validation & OOD Gate (`image_validator.py`):**
   - Stream upload and reject `> 15 MB` (`413 FILE_SIZE_EXCEEDED`).
   - Inspect **pure-Python magic bytes** + `Pillow.Image.verify()` (avoid `python-magic` / `libmagic` Windows DLL dependencies). Reject invalid signatures with `415 UNSUPPORTED_FORMAT`, corrupted streams with `400 CORRUPTED_IMAGE`, and `< 64x64 px` with `400 IMAGE_TOO_SMALL`. Set `Image.MAX_IMAGE_PIXELS = 16_777_216`.
   - Emit non-blocking `quality_warnings[]` on `200 OK`: `COLOR_IMAGE_DETECTED` (mean HSV saturation `> 0.12` or RGB channel diff `> 15`), `SUSPECTED_NON_CXR_OOD` (aspect ratio `< 0.55` or `> 1.80`, Shannon entropy `< 2.5` bits, or `> 40%` clipped white border), `LOW_RESOLUTION` (shorter side `< 200 px`).
3. **Singleton `ModelRegistry` & Thread-Safe Grad-CAM++:**
   - Initialize models in FastAPI `lifespan` (`MODEL_LOAD_STRATEGY=preload|lazy`; preload fits `< 1.2 GB` VRAM on RTX 3060).
   - Guard each model with a dedicated **`asyncio.Lock`** and execute forward + `GradCAMPlusPlus` inside `starlette.concurrency.run_in_threadpool` on a bounded `ThreadPoolExecutor(max_workers=2)` to prevent PyTorch hook race conditions.
   - Default `explain_classes="positive_or_top1"` (supports `"all"` and `"none"`).
4. **Calibration Dispatch (Zero-Leakage Rule):**
   - `densenet121_chexpert` & `swin_tiny_chexpert`: load Platt `(a_c, b_c)` and `youden_j` thresholds from `ml/artifacts/calibration_and_thresholds.json` (`calibration_method="platt_scaling"`, `threshold_strategy="youden_j"`).
   - `xrv_densenet121_chex`: set `op_threshs=None, apply_sigmoid=False`, compute `sigmoid(raw_logits)` directly (`calibration_method="none_raw_sigmoid"`), and compare against XRV's native published thresholds (`threshold_strategy="xrv_native_op_threshs"`) — **never** `val_split.csv` Platt parameters.
5. **Deterministic Description (`BaseDescriptionGenerator` -> `DeterministicTemplateGenerator`):**
   - Combine calibrated tiers (`HIGH >= 0.75`, `MODERATE [thr, 0.75)`, `BORDERLINE [thr-0.10, thr)`, `LOW`) with Grad-CAM++ 6-zone radiological locations (`< 5 ms`, zero hallucination) and mandatory `limitations_notice`.

## Verification

- `uv run pytest tests/backend/ -q` must pass 100%, including `413`/`415`/`400` error contracts, `COLOR_IMAGE_DETECTED` OOD warnings, header/JSON disclaimer checks, and a **5-request concurrent `/analyze` stress test**.
- Warm GPU `/analyze` latency (`positive_or_top1`) must measure `< 500 ms` on RTX 3060.
