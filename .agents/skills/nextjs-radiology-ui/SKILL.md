---
name: nextjs-radiology-ui
description: >-
  Use this skill when building or verifying the Next.js App Router + TypeScript +
  Tailwind frontend under frontend/, including disclaimer safety gates, sample
  X-ray loading, interactive Grad-CAM++ overlay, Recharts confidence bars, and Zod schemas.
---

# Next.js Radiology Workspace Runbook (MVP Scope Locked)

Follow [PROJECT_DOCUMENTATION.md](../../../docs/PROJECT_DOCUMENTATION.md) Sections 1.4, 6.3, and 7 strictly.

## Strict MVP Scope Lock

- Build the single-model interactive workspace supporting **PNG/JPEG (`<= 15 MB`)** upload, **3 bundled de-identified sample CXRs**, and tab switching across the 3 registered MVP models (`densenet121_chexpert`, `swin_tiny_chexpert`, `xrv_densenet121_chex`).
- **Do NOT** implement side-by-side dual-model synchronized viewers (`/api/v1/compare`), DICOM `.dcm` uploaders, LLM description mode toggles, or PDF report exports during Phases 0–5.

## Tech Stack & Visual System

- **Stack:** Next.js `15/16` (App Router), React `19`, strict TypeScript `5.x`, Tailwind CSS `4`, `shadcn/ui`, `Recharts`, `Zod`, package manager `pnpm`.
- **Theme:** Dark-mode-first clinical slate (`#0B1120` canvas, `#111827` cards) to preserve radiograph grayscale contrast; colorblind-safe status badges (icon + text + numeric percentage).

## Mandatory Safety & UX Guardrails

1. **`DisclaimerBanner.tsx`:** Sticky, **non-dismissible** top warning banner mounted in `src/app/layout.tsx` across all viewports.
2. **`DisclaimerConsentModal.tsx`:** First-visit modal gated via `sessionStorage["lunka_consent_v1"]` requiring acknowledgment of non-diagnostic use and prohibition on uploading un-anonymized patient images / PHI before enabling upload.
3. **Copy Report Safety:** `DescriptionPanel.tsx` copy action must always include `limitations_notice` / non-diagnostic disclaimer text.

## Core Component Contracts

- **`XRayDropzone.tsx`:** Drag-and-drop PNG/JPEG uploader (`<= 15 MB` client pre-check) + 3 instant sample X-ray buttons from `public/samples/`. Cache the active `selectedFile: File` in parent workspace state so switching models re-calls `POST /api/v1/analyze` seamlessly.
- **`ModelSelector.tsx`:** Populate dynamically from `GET /api/v1/models`; display architecture family badge and `gold_test_macro_auroc`.
- **`OodWarningAlert.tsx`:** Render prominent amber warning callout whenever `quality_warnings` is non-empty (`COLOR_IMAGE_DETECTED`, `SUSPECTED_NON_CXR_OOD`, `LOW_RESOLUTION`).
- **`GradCamViewer.tsx`:**
  - Stack `input_metadata.display_preview_base64` with the selected pathology's transparent RGBA `heatmap_rgba_base64` + optional 6-zone SVG grid overlay.
  - Display radiological orientation markers: **`[R]` on viewer-left**, **`[L]` on viewer-right**.
  - Opacity slider (`0–100%`) and Original/Overlay split toggle operate **100% client-side at 60 FPS** (zero backend requests).
  - If the user clicks a pathology pill not yet present in `explainability.heatmaps` (when `explain_classes="positive_or_top1"`), trigger a lazy re-fetch with `explain_classes="all"`.
- **`ConfidenceChart.tsx`:** Horizontal `Recharts` bar chart displaying `calibrated_probability` (`0–100%`) with per-pathology dashed operating threshold markers and hover tooltip showing `raw_logit`, `calibrated_probability`, `threshold`, and `confidence_tier` (note clearly when `xrv_densenet121_chex` uses raw sigmoid + XRV native operating thresholds).
- **`lib/schemas.ts` & `lib/api-client.ts`:** Validate every backend JSON payload at runtime with `Zod` schemas mirroring FastAPI Pydantic v2 contracts; surface structured API `error.code` / `error.message` cleanly.

## Verification

- Run `pnpm --dir frontend tsc --noEmit`, `pnpm --dir frontend lint`, and `pnpm --dir frontend build` with zero errors.
- Verify consent modal gating, 3-sample loading, model switching, client-side opacity slider, and OOD warning rendering.
