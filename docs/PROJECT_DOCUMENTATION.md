# Web Application Supporting Chest X-Ray Analysis Using Neural Networks

**Master / Engineering Thesis — Initial Architectural & Machine Learning Specification**

| Metadata Field | Specification |
| :--- | :--- |
| **Document Version** | `1.0.0` |
| **Status** | Initial Architecture Blueprint (Pre-Implementation) |
| **Target Hardware** | AMD Ryzen 5 5600 (6C/12T), NVIDIA GeForce RTX 3060 12 GB GDDR6 (Ampere `sm_86`; 8 GB fallback documented), 32 GB DDR4 RAM |
| **Primary Dataset** | Stanford `CheXpert-v1.0-small` (Frontal AP/PA Radiographs) |
| **Core Model Families** | `DenseNet-121` (CNN), `Swin-Tiny` (Hierarchical ViT), `TorchXRayVision` (Medical Reference) *(Post-MVP Stretch: `ConvNeXt-Tiny`)* |
| **Regulatory Classification** | **Strictly Research & Educational Use Only — Not a Certified Medical Diagnostic Tool** |

---

## Table of Contents

1. [Executive Summary & Project Scope](#1-executive-summary--project-scope)
2. [Dataset & Preprocessing Strategy](#2-dataset--preprocessing-strategy)
3. [ML Architecture, Training & Benchmarking Methodology](#3-ml-architecture-training--benchmarking-methodology)
4. [Explainability (XAI) & Automated Image Description](#4-explainability-xai--automated-image-description)
5. [System Architecture & Tech Stack](#5-system-architecture--tech-stack)
6. [API Specification & Data Contracts](#6-api-specification--data-contracts)
7. [Frontend UX/UI Specification](#7-frontend-uxui-specification)
8. [Repository Structure](#8-repository-structure)
9. [Phased Implementation Roadmap](#9-phased-implementation-roadmap)
10. [Risks, Edge Cases & Thesis Defense Readiness](#10-risks-edge-cases--thesis-defense-readiness)

---

## 1. Executive Summary & Project Scope

### 1.1 Project Mission & Core Capabilities

This project delivers a reproducible, end-to-end research platform and full-stack web application supporting the analysis of frontal chest radiographs (CXRs) using deep neural networks. Rather than treating deep learning predictions as opaque black-box outputs, the system pairs calibrated multi-label classification with spatial visual explainability and structured, XAI-grounded textual reporting:

1. **Calibrated Multi-Label Pathology Classification:** Evaluates an uploaded chest X-ray across five clinically high-impact thoracic findings (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Pleural Effusion`), returning raw logits, post-hoc **Platt-calibrated probabilities**, and operating-point threshold flags.
2. **Interactive Visual Explainability (Grad-CAM++):** Computes per-pathology **Grad-CAM++** activation maps at inference time, delivered as transparent RGBA PNG overlays so users can inspect localized anatomical evidence interactively without backend round-trips.
3. **Automated Textual Image Description:** Synthesizes an auditable, structured radiographic summary grounded directly in calibrated model probabilities and the spatial anatomical zones highlighted by Grad-CAM++.
4. **Scientific Architecture Benchmarking:** Provides first-class runtime and offline comparison between a fine-tuned Convolutional Neural Network (`DenseNet-121`), a fine-tuned Hierarchical Vision Transformer (`Swin-Tiny`), and an external pre-trained medical imaging reference (`TorchXRayVision`).

### 1.2 Target Users

| User Persona | Primary Use Case | Core Needs |
| :--- | :--- | :--- |
| **Medical Students & Radiology Trainees** | Educational exploration of cardiopulmonary patterns and AI attention maps | Clear visual overlays, anatomical zone orientation (`R`/`L`), calibrated uncertainty cues, unambiguous non-diagnostic framing |
| **ML / Computer Vision Researchers** | Empirical comparison of CNN vs. Vision Transformer inductive biases and XAI faithfulness | Model switcher, raw logit and calibrated confidence inspection, reproducible benchmarks against `TorchXRayVision` |
| **Thesis Committee & Academic Reviewers** | Auditing scientific rigor, leakage prevention, calibration, and software engineering quality | Patient-level split guarantees, statistical testing (DeLong / bootstrap CIs), clean REST contracts, containerized deployment |

### 1.3 MVP vs. Stretch Goals Scope Matrix

| Capability Area | Minimum Viable Product (MVP — Required for Thesis) | Stretch Goals (Nice-to-Have / Post-MVP) |
| :--- | :--- | :--- |
| **Dataset & Views** | `CheXpert-v1.0-small` filtered to **Frontal (AP/PA)** views; strict patient-level splits | External zero-shot evaluation on `MIMIC-CXR-JPG` (pending PhysioNet credentialing); lateral-view model branch |
| **Target Pathologies** | 5 CheXpert competition pathologies (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Pleural Effusion`) | Expanded 14-label NLP head or `Support Devices` confounding analysis |
| **Model Lineup** | 3 integrated models: `densenet121_chexpert`, `swin_tiny_chexpert`, and `xrv_densenet121_chex` (reference) | `convnext_tiny_chexpert` parameter-matched CNN ablation (~28M params); `320x320` higher-resolution CNN ablation |
| **Calibration & Thresholds** | Per-class **Platt scaling** + **Youden's J** thresholds fitted strictly on `val_split.csv` for custom models & zero-shot `xrv_densenet121_mimic`; `xrv_densenet121_chex` uses pure `sigmoid(raw_logits)` + native `op_threshs` (zero `val_split.csv` fit) | Temperature scaling comparison; user-adjustable sensitivity/specificity operating mode |
| **Explainability (XAI)** | Per-pathology **Grad-CAM++** transparent RGBA PNG overlays + 6-zone anatomical extraction | Quantitative Insertion/Deletion AUC live inspector; Score-CAM offline ablation |
| **Automated Description** | **XAI-Grounded Deterministic Clinical Template Engine** (offline, zero hallucination) | Opt-in Hybrid **LLM Narrative Polisher** (Gemini API or local MedGemma/Ollama grounded strictly on JSON findings) |
| **Image Ingestion & OOD** | `PNG` and `JPEG` upload (max 15 MB); heuristic OOD/non-CXR quality warnings | Native **DICOM (`.dcm`)** parsing (`pydicom` + VOI LUT + `MONOCHROME1` inversion + PHI stripping); learned binary CXR-vs-OOD gate |
| **Backend & API** | FastAPI REST API (`/health`, `/models`, `/analyze`) with singleton `ModelRegistry` and thread-safe hooks | `POST /api/v1/compare` single-request multi-model comparison endpoint |
| **Frontend UX/UI** | Next.js App Router + TypeScript + Tailwind dark radiology workstation, opacity slider, Recharts confidence chart, 3 sample X-rays | Synchronized side-by-side dual-model Grad-CAM viewer; watermarked PDF report export |
| **Evaluation & Infra** | Full thesis evaluation suite (AUROC, PR-AUC, F1, Sens/Spec, ECE, Brier, 1,000-bootstrap CIs, DeLong test, Adebayo sanity check); Docker Compose (CPU & GPU) | Automated CI/CD pipeline running unit + Playwright E2E tests on PRs |

> **Strict MVP Scope Lock (Phases 0–5):** Implementation across Phases 0–5 is **strictly locked to MVP scope only**. Stretch features—specifically `ConvNeXt-Tiny`, native DICOM (`.dcm`) parsing via `pydicom`, `hybrid_llm` description mode, `POST /api/v1/compare`, lateral-view models, learned OOD gate, `320x320` ablation, and watermarked PDF export—**MUST NOT** be implemented during Phases 0–5 unless explicitly requested after Phase 5 is complete and verified.

### 1.4 Mandatory Legal & Ethical Disclaimer Architecture

> **Regulatory Notice:** This software is strictly an **academic research and educational decision-support prototype**. It is **NOT** cleared by the U.S. FDA, **NOT** CE-marked under the EU Medical Device Regulation (MDR 2017/745), and **MUST NOT** be used for primary clinical diagnosis, emergency triage, treatment planning, or patient management.

Because medical AI interfaces carry high automation-bias risk, the non-diagnostic boundary is enforced across **four independent architectural layers**:

1. **API Contract & Transport Layer:**
   - Every response from `GET /api/v1/models` and `POST /api/v1/analyze` embeds a mandatory, non-removable `disclaimer` object (`status`, `title`, `message`, `regulatory_classification`).
   - FastAPI middleware injects the HTTP response header `X-Medical-Disclaimer: RESEARCH-AND-EDUCATIONAL-USE-ONLY` on all `/api/v1/*` responses.
2. **Frontend UI Layer:**
   - A **sticky, non-dismissible top warning banner** remains anchored across every route and viewport size.
   - A **first-visit session consent modal** (persisted in `sessionStorage`) requires explicit user acknowledgment that the tool is non-diagnostic and that un-anonymized patient images containing Protected Health Information (PHI) must not be uploaded before enabling the upload dropzone.
   - A persistent legal notice appears in the application footer.
3. **Output & Textual Reporting Layer:**
   - The automated textual description generator appends a standardized non-diagnostic caveat paragraph (`Impression & Limitations`) that cannot be disabled by API parameters.
   - Any copied report text or exported visualization includes a mandatory research-only header/watermark.
4. **Data Privacy & Governance Layer:**
   - **Stateless In-Memory Processing:** Uploaded radiographs are decoded, analyzed, and discarded from memory upon request completion. No uploaded user images are persisted to disk or databases in production mode.
   - **PHI Hygiene:** When DICOM support is enabled in Stretch Phase, all patient-identifying DICOM tags (`PatientName`, `PatientID`, `PatientBirthDate`, `InstitutionName`, etc.) are stripped in memory immediately after pixel-array extraction.

---

## 2. Dataset & Preprocessing Strategy

### 2.1 CheXpert vs. MIMIC-CXR Comparison & Selection

| Criterion | `CheXpert-v1.0-small` (Stanford) | `CheXpert-v1.0` (Full) | `MIMIC-CXR-JPG v2.1.0` (PhysioNet) | `MIMIC-CXR` (DICOM) |
| :--- | :--- | :--- | :--- | :--- |
| **Total Images & Studies** | 223,414 train (191,027 frontal, 32,387 lateral) + 234 official val (202 frontal) | Identical image count to `-small` | 377,110 images across 227,835 studies | Identical image count |
| **Unique Patients** | 64,540 (train) + 200 (official val) | Identical | 65,379 | Identical |
| **Disk Footprint** | **~11.1 GB zip (~11.5 GB extracted)** | ~439 GB | ~500+ GB | ~4.7 TB |
| **Native Resolution** | Downsampled (shorter side 320 px; ~320x390), 8-bit JPEG | Original hospital resolution (2000+ px) | Full-resolution JPEG | 12/16-bit raw DICOM |
| **Label Structure** | 14 CheXpert NLP labels (`1`, `0`, `-1` uncertain, blank); official `valid.csv` has 3-radiologist consensus | Identical | 14 CheXpert/NegBio NLP labels + free-text radiology reports | Identical + DICOM metadata |
| **Access Governance** | Stanford AIMI Data Use Agreement (DUA); typically approved within minutes to 1–2 days; **no CITI course required** | Same | PhysioNet credentialing + mandatory **CITI Data/Specimens ethics training** + reference verification (1–3 weeks) | Same |
| **Fit for Workstation** | **Optimal:** Fits entirely in OS page cache alongside 32 GB RAM; zero I/O bottleneck | Poor: ~439 GB degrades epoch I/O and preprocessing | Challenging: Exceeds typical single-NVMe project budget | Infeasible locally |

#### Hardware-Driven Dataset Recommendation

**Primary Dataset: `CheXpert-v1.0-small` (Frontal AP + PA radiographs only).**

- **Hardware Alignment:** On the target **Ryzen 5 5600 + RTX 3060 + 32 GB RAM** workstation, `CheXpert-v1.0-small` (~11.5 GB) resides cleanly on NVMe storage and fits comfortably within the 32 GB system memory page cache after the first epoch. Resizing ~320x390 JPEGs to `224x224` consumes negligible CPU overhead across 4 DataLoader workers on Windows (`spawn`, configurable up to 6 on Linux/WSL2), keeping the RTX 3060 GPU saturated at >95% utilization.
- **Clinical & Benchmarking Alignment:** Focusing on **Frontal (AP/PA)** radiographs (~191,027 training images + 202 radiologist-consensus validation images) avoids mixing geometrically incompatible lateral views into a single 2D spatial classifier, while aligning 1:1 with Stanford's official competition benchmark and `TorchXRayVision`'s `densenet121-res224-chex` weights.
- **Role of MIMIC-CXR:** `MIMIC-CXR-JPG` is intentionally excluded as the primary training source due to its ~500 GB footprint and multi-week PhysioNet credentialing dependency. Instead, cross-institutional generalization against MIMIC-CXR is evaluated cleanly using `TorchXRayVision`'s `densenet121-res224-mimic_ch` reference weights on our held-out CheXpert test splits.

### 2.2 Target Pathology Classes (5 CheXpert Competition Tasks)

| Index | Pathology Class | Radiographic Presentation | Morphological Scale | Rationale for CNN vs. ViT Comparison |
| :---: | :--- | :--- | :--- | :--- |
| `0` | **Atelectasis** | Linear/band-like or lobar volume loss with increased density and fissure/mediastinal shift | Focal to lobar | Evaluates sensitivity to sharp linear boundaries and subtle textural density shifts |
| `1` | **Cardiomegaly** | Enlarged cardiac silhouette (cardiothoracic ratio > 0.50 on PA projection) | **Global structural** | Ideal testbed for ViT long-range spatial attention comparing heart width to ribcage diameter |
| `2` | **Consolidation** | Homogeneous airspace opacification obscuring pulmonary vessels, often with air bronchograms | Focal to multi-lobar | Tests fine local parenchymal texture discrimination (CNN inductive bias strength) |
| `3` | **Edema** | Diffuse perihilar ("bat-wing") alveolar infiltrates, Kerley B lines, vascular cephalization | Bilateral / diffuse | Evaluates bilateral context aggregation and Grad-CAM++ multi-region localization |
| `4` | **Pleural Effusion** | Dependent blunting of costophrenic angles with meniscus sign or hemithorax opacification | Peripheral / basal | Tests preservation of peripheral image borders (justifies aspect-ratio padding over center cropping) |

### 2.3 Handling Medical Dataset Challenges

#### 2.3.1 Uncertainty Label (`-1`) Resolution Policy

In CheXpert's NLP-derived `train.csv`, radiological hedging (e.g., *"possible edema"*, *"cannot exclude consolidation"*) is encoded as `-1`. Following Irvin et al. (AAAI 2019) and Pham et al. (2021), treating all `-1` values uniformly degrades accuracy because hedging semantics vary by pathology:

| Strategy | Mapping Rule (`-1` -> Target) | Empirical Behavior & Trade-offs |
| :--- | :--- | :--- |
| **`U-Zeros`** | `-1` -> `0.0` | Penalizes uncertain findings as negative; suppresses false positives on `Consolidation` but under-predicts `Atelectasis` and `Edema` |
| **`U-Ones`** | `-1` -> `1.0` | Treats uncertainty as positive; boosts `Atelectasis` and `Edema` sensitivity but causes over-prediction and miscalibration on `Consolidation` |
| **`U-Ignore`** | Mask `loss[i, c] = 0` when `y == -1` | Avoids noisy pseudo-labels but discards informative borderline training samples (reduces effective sample size by ~15–25% for Atelectasis/Edema) |
| **`class_specific_lsr` (Primary)** | **Per-pathology mapping + Label Smoothing Regularization (LSR)** | **Recommended:** Combines Irvin et al.'s class-optimal mapping with soft targets to prevent logit overconfidence |

**Primary Training Policy (`class_specific_lsr`, configurable via YAML):**
- **Blank (`NaN`) -> `0.0`** (unmentioned findings treated as negative in chest radiology reporting).
- **`Atelectasis`: `U-Ones + LSR`** -> `-1` mapped to **`0.80`** (clinical hedging usually reflects true linear/subsegmental collapse).
- **`Edema`: `U-Ones + LSR`** -> `-1` mapped to **`0.80`** (mild pulmonary congestion is frequently hedged).
- **`Pleural Effusion`: `U-Ones + LSR`** -> `-1` mapped to **`0.80`** (small blunting is commonly noted as "trace/possible").
- **`Consolidation`: `U-Zeros + LSR`** -> `-1` mapped to **`0.15`** (radiologists frequently write *"atelectasis versus consolidation"* where expert panels resolve the ambiguity toward atelectasis).
- **`Cardiomegaly`: `U-Zeros + LSR`** -> `-1` mapped to **`0.15`** (borderline silhouette enlargement on portable AP films is heavily hedged).
- **Hard labels (`0` / `1`)** optionally retain `0.0` / `1.0` (or `0.05` / `0.95` in LSR ablation) during training, while **all validation/test evaluations use strictly binary ground truth (`0` / `1`)**.
- **Thesis Ablation:** The training pipeline exposes `uncertainty_policy: class_specific_lsr | u_zeros | u_ones | u_ignore` in YAML configs so an ablation comparing `U-Zeros`, `U-Ignore`, and `class_specific_lsr` is directly reportable.

#### 2.3.2 Severe Class Imbalance

CheXpert exhibits pronounced class imbalance (for example, `Consolidation` has roughly 1:10–1:14 positive-to-negative ratio in frontal studies, whereas `Pleural Effusion` and `Lung Opacity` are substantially more prevalent).

- Compute per-class positive weights **exclusively from `train_split.csv`**:
  `pos_weight[c] = N_neg[c] / max(N_pos[c], 1)`
- Apply **stability clipping** `torch.clamp(pos_weight, min=1.0, max=10.0)` inside `BCEWithLogitsLoss(pos_weight=...)` to prevent gradient spikes from minority classes.
- **Calibration Safeguard:** Because `pos_weight > 1` mathematically shifts predicted log-odds upward by `ln(pos_weight)` (overestimating absolute risk), raw model probabilities **must** undergo post-hoc **Platt calibration** on `val_split.csv` before display or thresholding (see Section 3.3).

#### 2.3.3 Strict Patient-Level Zero-Leakage Splitting Protocol

Splitting at the image or study level leaks patient anatomy (chest wall hardware, body habitus, chronic cardiomegaly) across train and test folds, inflating AUROC artificially.

1. **Patient ID Extraction & Filtering:**
   - Parse `patient_id` via regex `patient\d+` from CheXpert's `Path` column (e.g., `CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg` -> `patient00001`).
   - Filter strictly to `Frontal/Lateral == "Frontal"`.
2. **4-Partition Architecture:**
   - **Partition A — `train_split.csv` (80% of `train.csv` patients, ~51,632 patients / ~152,800 frontal images):** Used for gradient updates and computing `pos_weight`.
   - **Partition B — `val_split.csv` (10% of `train.csv` patients, ~6,454 patients / ~19,100 frontal images):** Used for early stopping, hyperparameter tuning, uncertainty-policy ablation, **Platt calibration fitting**, and **Youden's J threshold selection** strictly for custom models (`densenet121_chexpert`, `swin_tiny_chexpert`) and zero-shot `xrv_densenet121_mimic` (never touched by `xrv_densenet121_chex`).
   - **Partition C — `internal_test_split.csv` (10% of `train.csv` patients, ~6,454 patients / ~19,100 frontal images):** Held out completely until final evaluation; provides high statistical power (~19k images) for comparing `DenseNet-121`, `Swin-Tiny`, `ConvNeXt-Tiny`, and zero-shot `xrv:densenet121-res224-mimic_ch` (zero CheXpert overlap).
   - **Partition D — `gold_test_valid.csv` (100% of Stanford's official `valid.csv` filtered to Frontal, 200 patients / 202 images):** Manually adjudicated by 3 board-certified radiologists; **never touched during training, early stopping, calibration, or threshold fitting**. Because `TorchXRayVision`'s `densenet121-res224-chex` was pre-trained on Stanford's `train.csv`, `gold_test_valid.csv` serves as the **leakage-free clinical gold-standard benchmark** across custom models and XRV alike.
3. **Stratification & Integrity Enforcement:**
   - Aggregate binary pathology presence per `patient_id` and apply multi-label grouped stratification (`iterative-stratification` / `MultilabelStratifiedKFold`) with fixed `seed=42`.
   - Persist frozen manifests in `ml/data/splits/` alongside a `split_checksums.sha256` file.
   - Enforce automated pre-flight `pytest` assertions verifying `patients(train) ∩ patients(val) == ∅`, `patients(train) ∩ patients(internal_test) == ∅`, `patients(val) ∩ patients(internal_test) == ∅`, and zero overlap with `gold_test_valid.csv`.

### 2.4 Image Preprocessing & Medically Valid Augmentation Pipeline

#### Ingestion & Contrast Normalization
- **MVP Formats:** 8-bit / 16-bit `PNG` and `JPEG` decoded safely via Pillow/OpenCV in grayscale (`L`), converted to canonical `uint8` / `float32` representation.
- **DICOM Support (Stretch Goal):** Read `.dcm` via `pydicom` (`stop_before_pixels=False`); apply DICOM `RescaleSlope` and `RescaleIntercept`, apply `apply_voi_lut()`, check `PhotometricInterpretation == "MONOCHROME1"` and invert pixel intensities (`max - img`) so air spaces are dark and bone/effusion are bright (`MONOCHROME2` convention); scrub all PHI tags in memory.
- **CLAHE Ablation:** Conservative Contrast Limited Adaptive Histogram Equalization (`cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`) is disabled by default and evaluated as a controlled ablation on `val_split.csv`. *Rationale:* Aggressive CLAHE equalizes local contrast across lung fields, which can visually mimic or obscure diffuse low-frequency attenuation differences critical for grading `Edema` and `Consolidation`.

#### Model-Specific Spatial & Intensity Transforms
- **Custom `timm` Models (`DenseNet-121`, `Swin-Tiny`, `ConvNeXt-Tiny`):**
  1. `Albumentations.LongestMaxSize(max_size=224, interpolation=cv2.INTER_AREA)` — preserves exact thoracic aspect ratio.
  2. `Albumentations.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, fill=0)` — prevents cropping peripheral costophrenic angles (`Pleural Effusion`) or lateral rib margins (`Cardiomegaly` CTR reference).
  3. Stack grayscale `[H, W]` -> `[H, W, 3]` RGB-compatible array and normalize with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **TorchXRayVision Reference Adapter:**
  1. Convert to single-channel grayscale `[H, W]`.
  2. Scale intensities via `xrv.datasets.normalize(img, maxval=255)` into **`[-1024, 1024]`** (mandatory XRV intensity convention).
  3. Apply `xrv.datasets.XRayCenterCrop()` followed by `xrv.datasets.XRayResizer(224)` -> `[1, 1, 224, 224]`.

#### Medically Valid vs. Forbidden Augmentations (`albumentations==2.0.8`)

| Augmentation | Status | Parameters (Train Only) | Clinical / Anatomical Justification |
| :--- | :---: | :--- | :--- |
| **Mild Geometric Affine** | **VALID** | `Affine(scale=(0.92, 1.08), translate_percent=(-0.05, 0.05), rotate=(-10, 10), fill=0, p=0.7)` | Models natural patient positioning variance, slight respiratory depth differences, and minor gantry tilt |
| **Mild Brightness / Contrast** | **VALID** | `RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5)` | Models modest X-ray tube exposure (`kVp`/`mAs`) variation without inverting tissue attenuation |
| **Mild Sensor Noise** | **VALID** | `GaussNoise(std_range=(0.01, 0.03), p=0.25)` | Simulates low-dose detector quantum mottle |
| **Vertical Flip** | **FORBIDDEN** | — | Inverts gravity: pleural effusions float to apices and diaphragms sit superiorly (physically impossible) |
| **Horizontal Flip** | **FORBIDDEN** | — | Reverses cardiac situs (>99.98% levocardia -> artificial dextrocardia), corrupting `Cardiomegaly` priors and breaking `Left`/`Right` lung zone XAI reporting |
| **Aggressive RandomResizedCrop** | **FORBIDDEN** | Any `scale < 0.85` | Clips peripheral costophrenic angles or cardiac borders while preserving positive image-level labels (injects false-positive label noise) |
| **Color / Inversion / >15° Rotation** | **FORBIDDEN** | — | Corrupts radiological grayscale attenuation physics and mimics `MONOCHROME1` polarity errors |

---

## 3. ML Architecture, Training & Benchmarking Methodology

### 3.1 Transfer Learning & Model Family Comparison

| Role | Identifier (`model_id`) | Backbone (`timm` / `xrv`) | Params | Input Size | Architectural Rationale |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Primary Custom CNN** | `densenet121_chexpert` | `timm`: `densenet121.ra_in1k` | 7.98M | 224x224 | Canonical CheXNet/CheXpert architecture; dense feature concatenation preserves low-level lung textures; enables exact architectural parity against XRV |
| **Primary Custom ViT** | `swin_tiny_chexpert` | `timm`: `swin_tiny_patch4_window7_224.ms_in22k_ft_in1k` | 28.3M | 224x224 | Hierarchical shifted-window attention builds multi-scale maps (`56x56 -> 7x7`) capturing both focal opacities and global cardiothoracic ratios; ~3x fewer params and ~2x faster on RTX 3060 than vanilla `vit_base_patch16_224` (86.6M), avoiding small-feature loss of `16x16` patching |
| **Parameter-Matched CNN Ablation (Stretch)** | `convnext_tiny_chexpert` | `timm`: `convnext_tiny.fb_in22k_ft_in1k` | 28.6M | 224x224 | Isolates inductive bias (pure 7x7 depthwise CNN vs. shifted-window self-attention) at identical ~28M capacity and ImageNet-22K pretraining |
| **Medical Reference (Same-Domain)** | `xrv_densenet121_chex` | `torchxrayvision`: `densenet121-res224-chex` | 7.98M | 224x224 | Off-the-shelf CheXpert-trained medical model; benchmarked **strictly on untouched `gold_test_valid.csv`** |
| **Medical Reference (Cross-Domain)** | `xrv_densenet121_mimic` | `torchxrayvision`: `densenet121-res224-mimic_ch` | 7.98M | 224x224 | Trained solely on Beth Israel MIMIC-CXR; zero CheXpert overlap — evaluated on both `internal_test_split.csv` and `gold_test_valid.csv` to measure domain shift |

### 3.2 Training Specification & Hardware Budget (RTX 3060 12 GB + Ryzen 5 5600)

- **Classification Head:** Replace backbone classifier with `nn.Dropout(p=0.2) -> nn.Linear(in_features, 5)` emitting raw unconstrained logits (`float32` outside autocast). Never apply `Softmax` across independent multi-label targets.
- **Two-Stage Fine-Tuning Schedule:**
  - *Stage 1 (Epoch 1):* Freeze backbone; train classification head only (`lr = 1e-3`, `AdamW`) to prevent early random-head gradients from destabilizing pre-trained filters/attention weights.
  - *Stage 2 (Epochs 2–12):* Unfreeze full network with discriminative learning rates:
    - **`DenseNet-121`:** backbone `lr = 1e-4`, head `lr = 5e-4`, `weight_decay = 1e-2`.
    - **`Swin-Tiny` / `ConvNeXt-Tiny`:** backbone `lr = 5e-5`, head `lr = 3e-4`, `weight_decay = 5e-2`, `drop_path_rate = 0.2`.
- **Loss Function:** `torch.nn.BCEWithLogitsLoss(pos_weight=clipped_pos_weight)` (or masked `BCEWithLogitsLoss(reduction='none')` for the `U-Ignore` ablation).
- **Optimizer & LR Scheduler:** `AdamW` with linear warmup over the first 5% of Stage 2 steps followed by `CosineAnnealingLR(eta_min=1e-6)`; gradient norm clipping `max_norm = 1.0`.
- **Mixed Precision & Memory Profile:**
  - Use `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` — natively supported on RTX 3060 Ampere (`sm_86`), eliminating FP16 gradient underflow without needing `GradScaler` (fallback to `float16 + GradScaler` if run on pre-Ampere hardware).
  - Effective batch size = **64** across all custom runs for fair hyperparameter parity:
    - `DenseNet-121`: `batch_size = 64`, `grad_accum = 1` (~4.2 GB VRAM, ~3 min/epoch, ~35 min total).
    - `Swin-Tiny` / `ConvNeXt-Tiny`: `batch_size = 32`, `grad_accum = 2` (~6.1 GB VRAM, ~4.5–5.5 min/epoch, ~55 min total).
    - *8 GB RTX 3060 Fallback Profile:* `batch_size = 16`, `grad_accum = 4` (~3.8 GB VRAM, identical effective batch size 64).
- **DataLoader Tuning:** Default to `num_workers = 4` in YAML configs for native **Windows (`spawn` multiprocessing)** to avoid high per-worker RAM duplication and slow epoch startup overhead (configurable up to `num_workers = 6` on **Linux / WSL2 (`fork`)** to match the 6 physical Ryzen 5 5600 cores), paired with `pin_memory = True`, `persistent_workers = True`, and `prefetch_factor = 2`.
- **Early Stopping & Reproducibility:**
  - Monitor `val_split.csv` **Macro AUROC** after every epoch (`patience = 4`), retaining the highest-Macro-AUROC checkpoint (`best.pt`).
  - Fix global seed `42` across `random`, `numpy`, `torch`, `torch.cuda`, and `albumentations`; log all configs, git commit hashes, learning curves, and artifacts to local **MLflow** (`ml/mlruns/`).

### 3.3 Evaluation Metrics, Probability Calibration & Thresholding

#### Discrimination & Statistical Rigor (Thesis Requirements)
- **Primary Ranking Metric:** Per-class **AUROC** and **Macro AUROC** across the 5 target pathologies.
- **Imbalance-Aware Metric:** **PR-AUC (Average Precision)** per class and Macro PR-AUC (crucial where positive prevalence < 15%).
- **Operating-Point Metrics:** **F1-score**, **Sensitivity (Recall)**, **Specificity**, **PPV**, and **NPV** computed at the frozen operating threshold, alongside exported **ROC** and **Precision-Recall** curve coordinates.
- **Statistical Hypothesis Testing & Power Design:**
  - Compute **95% Confidence Intervals** via **1,000-iteration patient-clustered bootstrapping** (resampling by `patient_id` with replacement so correlated longitudinal studies of the same patient are sampled together).
  - Perform **two-sided paired DeLong's test** on AUROC differences:
    - **`internal_test_split.csv` (~19,100 images, ~6,454 patients)** serves as the **primary statistically powered split** for paired DeLong testing between `DenseNet-121`, `Swin-Tiny`, and zero-shot `xrv_densenet121_mimic`.
    - **`gold_test_valid.csv` (202 frontal images, 200 patients)** serves as the radiologist-consensus clinical benchmark; because `N = 202` is **underpowered for small AUROC differences** (e.g., `0.01–0.02`), DeLong p-values on `gold_test_valid.csv` are reported as supplementary clinical-consensus evidence alongside 95% CIs rather than definitive superiority claims.

#### Post-Hoc Platt Calibration & Youden Threshold Selection
> **Zero-Leakage Calibration Boundary:** Fitting Platt scaling and Youden's J thresholds on `val_split.csv` applies **strictly** to custom fine-tuned models (`densenet121_chexpert`, `swin_tiny_chexpert`) and zero-shot cross-domain `xrv_densenet121_mimic`. **`xrv_densenet121_chex` MUST NEVER be calibrated or threshold-tuned on `val_split.csv`**, because `val_split.csv` originates from Stanford's `train.csv` on which XRV CheXpert was already pre-trained.

1. **Per-Class Platt Scaling (`val_split.csv` only, custom & MIMIC zero-shot models):**
   For each class `c`, collect validation logits `z_c` and ground-truth labels `y_c` on `val_split.csv` and fit logistic regression parameters `(a_c, b_c)` minimizing negative log-likelihood:
   `p_cal(c) = sigmoid(a_c * z_c + b_c)`
   Because Platt scaling is strictly monotonic per class, **per-class AUROC is 100% preserved** while removing systematic overconfidence and `pos_weight` logit shifts.
2. **Calibration Verification Metrics:** Evaluate **Expected Calibration Error (ECE, 15 equal-width bins)**, **Brier Score**, and **Reliability Diagrams** before and after Platt scaling on `internal_test_split.csv` (and raw `sigmoid(raw_logits)` for `xrv_densenet121_chex` on `gold_test_valid.csv`).
3. **Operating Threshold Selection (`val_split.csv` only, custom & MIMIC zero-shot models):**
   - Primary default threshold: **Youden's J Statistic**, maximizing `Sensitivity(t) + Specificity(t) - 1` on calibrated validation probabilities (balances screening recall and false alarms without arbitrary `0.50` assumptions).
   - Also compute and store **F1-optimal** thresholds in `calibration_and_thresholds.json` for comparative thesis analysis. For `xrv_densenet121_chex`, persist only XRV's native published `op_threshs` (plus raw `0.50` baseline reference) with no `val_split.csv` fitting.

### 3.4 Leakage-Free Reference Model Benchmarking Protocol

To ensure an academically defensible, apples-to-apples benchmark against `TorchXRayVision`:

1. **Dual-Split Integrity:**
   - **Never** evaluate **or fit calibration/threshold parameters** for `xrv:densenet121-res224-chex` on `val_split.csv` or `internal_test_split.csv`, because both splits derive from Stanford's `train.csv` on which XRV's CheXpert weights were pre-trained.
   - Benchmark all MVP models (`densenet121_chexpert`, `swin_tiny_chexpert`, `xrv_densenet121_chex`, and `xrv_densenet121_mimic`) together on untouched **`gold_test_valid.csv` (202 frontal images, 200 patients)** as the radiologist-consensus clinical benchmark.
   - Benchmark custom models alongside zero-shot **`xrv_densenet121_mimic`** on **`internal_test_split.csv` (~19,100 images)** as the **primary statistically powered split** for paired DeLong testing and tight 95% bootstrap CIs.
2. **Dynamic Pathology Index Mapping:**
   - `TorchXRayVision` models always expose an 18-element output vector (`model.pathologies`), where untrained classes for CheXpert (e.g., `Hernia`, `Nodule`, `Emphysema`) emit uncalibrated random weights and `"Pleural Effusion"` is named **`"Effusion"`**.
   - Map target indices dynamically at load time via `model.pathologies.index(xrv_name)` (`{"Pleural Effusion": "Effusion", ...}`) and discard the remaining 13 indices.
3. **Mandatory Raw-Logit Extraction (`op_threshs = None`) & Zero-Leakage Calibration:**
   - By default, `xrv.models.DenseNet` applies `op_norm` inside `forward()` when `op_threshs` is populated, piecewise-rescaling probabilities so XRV's internal operating point equals `0.5`. This distorts ranking probabilities, ECE curves, and Grad-CAM gradients.
   - Explicitly set **`model.op_threshs = None`** and **`model.apply_sigmoid = False`** in the XRV adapter so it outputs **pure raw logits** identically to our custom `timm` models.
   - For **`xrv_densenet121_chex`**, evaluate on `gold_test_valid.csv` using pure **`sigmoid(raw_logits)`** for ranking and calibration metrics (AUROC, PR-AUC, ECE, Brier) and **XRV's native published `op_threshs`** (plus raw `0.50` baseline logged for transparency) for thresholded metrics and runtime binary flags—**never** fitting Platt scaling or Youden's J on `val_split.csv`.
   - Apply `val_split.csv` Platt calibration and Youden's J thresholding strictly to custom models (`densenet121_chexpert`, `swin_tiny_chexpert`) and zero-shot `xrv_densenet121_mimic`.
4. **Native Preprocessing Fidelity:** Custom `timm` models receive `[B, 3, 224, 224]` aspect-padded ImageNet-normalized tensors; XRV receives `[B, 1, 224, 224]` `[-1024, 1024]` `XRayCenterCrop + XRayResizer` tensors so neither model is handicapped by domain-mismatched scaling.

```mermaid
flowchart TD
    A["Raw CheXpert-v1.0-small"] --> B["Filter Frontal AP/PA Views & Extract patient_id"]
    B --> C{"Strict Patient-Level Split (seed=42)"}
    C -->|"80% Patients"| D["train_split.csv (~152.8k images)"]
    C -->|"10% Patients"| E["val_split.csv (~19.1k images)"]
    C -->|"10% Patients"| F["internal_test_split.csv (~19.1k images)"]
    A -->|"Official Valid Frontal"| G["gold_test_valid.csv (202 images, 3-Radiologist Consensus)"]

    D --> H["Apply Uncertainty Policy (class_specific_lsr) & Compute Clipped pos_weight"]
    H --> I["Fine-Tune Custom Models (DenseNet-121, Swin-Tiny) with AMP bfloat16 + MLflow"]
    I --> J["Select Best Checkpoint by val_split Macro AUROC"]
    E --> J

    J --> K["Fit Platt Calibration & Youden J on val_split (Custom + XRV MIMIC Only)"]
    E --> K
    XRV_CHEX["XRV CheXpert Pre-Trained (Raw Sigmoid + Native op_threshs, Zero val_split Fit)"] --> M

    K --> L["Powered Benchmark: Custom + XRV MIMIC on internal_test_split (DeLong + CIs)"]
    F --> L
    K --> M["Clinical Consensus Benchmark: Custom + XRV CheXpert + XRV MIMIC on gold_test_valid"]
    G --> M

    L --> N["Compute AUROC, PR-AUC, ECE, Brier, 1000x Bootstrap CIs & DeLong Tests"]
    M --> N
    N --> O["Freeze Model Checkpoints + calibration_and_thresholds.json + Thesis Figures"]
```

---

## 4. Explainability (XAI) & Automated Image Description

### 4.1 Grad-CAM++ Implementation Across CNN and ViT Architectures

We adopt **Grad-CAM++** (`pytorch_grad_cam.GradCAMPlusPlus`, package `grad-cam~1.5.7`) as the default visual explanation algorithm. Unlike standard Grad-CAM, which averages gradients globally and tends to highlight only the single most prominent lesion, Grad-CAM++ computes second- and third-order gradient weights per spatial location, producing sharper coverage for **bilateral or diffuse thoracic findings** (e.g., bilateral pleural effusions, diffuse pulmonary edema).

#### Exact Target Layers, Tensor Shapes & Critical Framework Pitfalls

| Architecture | Target Layer Reference (`pytorch-grad-cam`) | Spatial Activation Shape | `reshape_transform` Required? | Critical Implementation Pitfall & Fix |
| :--- | :--- | :---: | :---: | :--- |
| **`DenseNet-121` (`timm` & `xrv`)** | `[model.features.denseblock4.denselayer16]` | `[B, 1024, 7, 7]` | No (standard `BCHW`) | **In-place ReLU RuntimeError:** `DenseNet.forward()` runs `F.relu(out, inplace=True)` right after `features.norm5`. Hooking `norm5` crashes backward hooks. **Fix:** Always target `denseblock4.denselayer16` (or `denseblock4`) prior to the in-place ReLU. |
| **`ConvNeXt-Tiny` (`timm`)** | `[model.stages[-1].blocks[-1].norm]` | `[B, 768, 7, 7]` | No (`timm` stage output is `BCHW`) | Verify tensor shape at unit-test time in case custom pooling alters layout; target block `norm` before head pooling. |
| **`Swin-Tiny` (`timm >= 1.0`)** | `[model.layers[-1].blocks[-1].norm1]` | **`[B, 7, 7, 768]` (`BHWC`)** | **Yes** (`swin_reshape_transform`) | **4D `BHWC` vs. 3D `BLC` Mismatch:** Modern `timm >= 1.0` Swin blocks preserve 4D channels-last `[B, H, W, C]` (`[1, 7, 7, 768]`) rather than legacy 3D `[B, 49, 768]`. Legacy `reshape(B, 7, 7, C)` fails on 4D tensors. **Fix:** Inspect `tensor.ndim` defensively. |
| **Pure `ViT` (if ablated)** | `[model.blocks[-1].norm1]` | `[B, 197, 768]` (`BLC`) | **Yes** (`vit_reshape_transform`) | Slice off index `0` (`[CLS]` token) via `tensor[:, 1:, :]` before reshaping remaining `196` tokens into `14x14`. |

#### Defensive `swin_reshape_transform` Specification

```python
def swin_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    """Convert timm Swin block output (BHWC in timm>=1.0 or BLC in legacy) to BCHW."""
    if tensor.ndim == 4:
        # timm >= 1.0: [B, H, W, C] -> [B, C, H, W]
        return tensor.permute(0, 3, 1, 2).contiguous()
    if tensor.ndim == 3:
        # Legacy [B, H*W, C] -> [B, C, H, W] (no CLS token in Swin)
        batch_size, num_tokens, channels = tensor.shape
        side = int(num_tokens ** 0.5)
        if side * side != num_tokens:
            raise ValueError(f"Expected square token grid, got {num_tokens} tokens.")
        return tensor.reshape(batch_size, side, side, channels).permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Unsupported Swin activation tensor ndim={tensor.ndim}")
```

#### Gradient Target & Transparent RGBA Overlay Generation
1. **Raw Logit Targeting:** Always execute `GradCAMPlusPlus` against raw pre-sigmoid logits with `ClassifierOutputTarget(class_idx)` (ensuring `xrv.op_threshs = None, apply_sigmoid = False` for reference models) so saturated sigmoid outputs (`p -> 0.999`) never suffer vanishing gradients.
2. **Spatial Normalization & Rendering:**
   - Normalize raw CAM per image/class to `[0.0, 1.0]` (`cam / (cam.max() + 1e-8)`).
   - Upsample from `7x7` to display resolution **`512x512`** using bicubic interpolation (`cv2.INTER_CUBIC`), clipped to `[0, 1]`.
   - Apply perceptually uniform **`inferno`** colormap (default; `turbo` or `jet` selectable via API).
   - **Transparent RGBA PNG Encoding:** Generate a 4-channel RGBA PNG where pixels below noise floor `alpha_threshold = 0.15` have `alpha = 0` and activations `[0.15, 1.0]` scale linearly to `alpha = [0, 235]`. Encoding only the transparent heatmap overlay allows the Next.js frontend to stack it over the normalized X-ray and adjust opacity `0–100%` at **60 FPS** on the client with zero server round-trips.
3. **Quantitative XAI Verification (Thesis Defense):**
   - **Faithfulness (Insertion & Deletion AUC):** Progressively reveal or mask top-activated pixels on `gold_test_valid.csv` (`N=202`) and measure predicted probability AUC drop/rise vs. random baselines.
   - **Sanity Check (Adebayo et al., 2018):** Randomize final classification head and top backbone block weights sequentially and verify Grad-CAM++ structural similarity (`SSIM`) drops sharply, proving explanations depend on learned weights rather than acting as edge detectors.

### 4.2 Automated Textual Description Engine

#### Architectural Trade-off Comparison

| Option | Latency & Cost | Reliability & Determinism | Privacy / PHI Safety | Thesis Suitability |
| :--- | :--- | :--- | :--- | :--- |
| **1. XAI-Grounded Deterministic Clinical Template Engine (Primary / MVP)** | **< 5 ms**, zero API cost, 100% offline | **100% deterministic**, auditable, **zero hallucination** | **Zero external data egress** | **Highest:** Directly maps calibrated probabilities + Grad-CAM++ anatomical focus into structured text |
| **2. Cloud Multimodal VLM (e.g., Gemini API)** | +1.0–3.0 s, API key/cost, requires internet | High fluency, but prone to visual hallucination if given raw pixels | Unacceptable for sensitive images without BAA/explicit consent | Risky as sole primary engine; weak scientific traceability |
| **3. Local Open-Weights VLM (e.g., MedGemma-4B / Qwen2.5-VL 4-bit)** | +3.5–8.0 s, **consumes +4–6 GB VRAM** | Fluent, offline, but risks VRAM contention with inference models on 12 GB RTX 3060 | Offline/private | Heavy resource footprint for 12 GB VRAM budget |

#### Recommended Architecture: Strategy Pattern (`BaseDescriptionGenerator`)

- **MVP Primary (`template` mode): XAI-Grounded Deterministic Clinical Template Engine**
  1. **Anatomical Zone Extraction:** Partition each active pathology's `[512, 512]` normalized Grad-CAM++ map into a standard 6+1 frontal radiological grid observing **standard radiological viewing orientation (viewer-left = patient's anatomical Right hemithorax)**:
     - Horizontal split: `Right Lung` (`0–40%` width), `Central / Cardiomediastinal` (`35–65%` width), `Left Lung` (`60–100%` width).
     - Vertical split: `Upper Zone` (`0–33%` height), `Mid Zone` (`33–67%` height), `Lower / Basal Zone` (`67–100%` height).
     - Extract zones whose mean activation exceeds `0.45` (or top-2 peak zones) and exact `(x, y)` peak coordinates in `[0.0, 1.0]`.
  2. **Calibrated Probability Tiering:**
     - `HIGH`: `calibrated_probability >= 0.75` (*"Prominent radiographic features suggestive of..."*)
     - `MODERATE`: `threshold <= calibrated_probability < 0.75` (*"Moderate model confidence for..."*)
     - `BORDERLINE`: `max(0.0, threshold - 0.10) <= calibrated_probability < threshold` (*"Borderline/equivocal signal below operating threshold for..."*)
     - `LOW`: `calibrated_probability < threshold - 0.10` (*"No significant evidence detected within trained scope."*)
  3. **Structured Output Sections:** Emits `summary` (1–2 sentence overview), `findings[]` (bulleted per positive/borderline pathology combining probability tier + Grad-CAM++ anatomical focus, e.g., *"Pleural Effusion (Calibrated probability: 84.2%, High; attention concentrated in the right lower / basal zone)"*), `impression` (concise synthesis or *"No target pathologies exceeded calibrated operating thresholds"*), and `limitations_notice` (mandatory non-diagnostic statement + explicit note that only 5 target conditions are evaluated).
- **Stretch Opt-In (`hybrid_llm` mode):** Passes **only the structured JSON findings and anatomical zone labels** (never raw pixels or patient identifiers) to a configurable LLM narrative polisher with a `3.0 s` timeout and automatic fallback to `template` mode on failure or offline execution.

---

## 5. System Architecture & Tech Stack

### 5.1 Recommended Production Tech Stack

| Layer | Technology / Package | Pinned Version / Spec | Engineering Rationale |
| :--- | :--- | :--- | :--- |
| **Runtime & Env** | Python + `uv` | Python `3.11.x`, `uv` | Fast deterministic dependency resolution (`pyproject.toml` + `uv.lock`) across Windows and Linux Docker |
| **Deep Learning** | PyTorch + CUDA | `torch >=2.6,<2.16` (CUDA `12.4+`) | Native `bfloat16` AMP on RTX 3060 Ampere (`sm_86`) and `torch.inference_mode()` |
| **Vision Models** | `timm` + `torchxrayvision` | `timm ~1.0.31`, `torchxrayvision ~1.5.7` | Unified pretrained CNN/ViT hub + standard CheXpert/MIMIC medical baselines |
| **Explainability** | `grad-cam` (`pytorch-grad-cam`) | `1.5.7` | Supports `GradCAMPlusPlus` with custom `reshape_transform` for Swin/ViT |
| **Image & Augs** | `albumentations`, `opencv-python-headless`, `Pillow` | `albumentations==2.0.8` | Headless OpenCV prevents GUI library bloat in Docker; Pillow handles safe image decoding and bomb protection |
| **Stats & Tracking** | `scikit-learn`, `scipy`, `iterative-stratification`, `mlflow` | Latest stable | Platt calibration (`LogisticRegression`), bootstrap CIs, DeLong test, local offline experiment tracking |
| **Backend API** | FastAPI + Uvicorn + Pydantic v2 | `fastapi >=0.115`, `pydantic >=2.9` | Strict schema validation, async lifecycle management, automatic OpenAPI docs |
| **MIME Inspection** | Pure-Python magic-byte signature check + `Pillow` | Built-in (`imghdr`-replacement) | **Avoids `python-magic` / `libmagic` Windows DLL issues** while remaining stricter than header MIME trust |
| **Frontend Web** | Next.js (App Router) + React + TypeScript | Next.js `15/16`, React `19`, TS `5.x` | Modern SSR/CSR hybrid, strict static typing, fast Turbopack builds |
| **UI, Charts & Validation** | Tailwind CSS `4`, `shadcn/ui`, `Recharts`, `Zod` | Latest stable | Accessible clinical dark UI, responsive threshold bar charts, runtime API payload verification |
| **Containerization** | Docker + Docker Compose | `docker-compose.yml` + `docker-compose.gpu.yml` | Clean separation between portable CPU inference and NVIDIA Container Toolkit GPU acceleration |

### 5.2 End-to-End System Architecture Diagram

```mermaid
flowchart LR
    subgraph Client["Browser Client (Next.js App Router + TypeScript)"]
        UI["Radiology Analysis Workspace"]
        State["Client File Cache & Opacity Controls"]
    end

    subgraph API["FastAPI Backend Gateway"]
        MW["Disclaimer Header & CORS Middleware"]
        Val["Magic-Byte, Size (15MB) & OOD Validator"]
        Orch["Analysis Orchestrator"]
    end

    subgraph Inference["Inference & XAI Runtime (Singleton Lifespan)"]
        Reg["ModelRegistry (DenseNet-121, Swin-Tiny, XRV Ref)"]
        Lock["Per-Model asyncio.Lock + ThreadPoolExecutor"]
        Cal["Platt Calibration & Youden Threshold Engine"]
        XAI["Grad-CAM++ Engine -> RGBA PNG + 6-Zone Extractor"]
        Desc["Description Engine (Template Primary / Hybrid Opt-In)"]
    end

    subgraph Store["Local Artifact Store"]
        Ckpt["Model Weights (.pt) & Calibration JSONs"]
        Samples["De-identified Demo X-Rays"]
    end

    UI -->|"POST /api/v1/analyze (multipart/form-data)"| MW
    MW --> Val
    Val -->|"Validated Grayscale Array + Warnings"| Orch
    Orch --> Lock
    Lock --> Reg
    Reg -->|"Raw Logits & Feature Hooks"| Cal
    Reg -->|"Raw Logits + Backward Gradients"| XAI
    Cal --> Desc
    XAI --> Desc
    Desc -->|"JSON Response + X-Medical-Disclaimer"| MW
    MW --> UI
    Ckpt -.->|"Loaded at Startup"| Reg
    Samples -.->|"Served by Frontend"| UI
```

### 5.3 Performance, Concurrency & Resource Management

1. **Singleton Model Lifecycle (`lifespan`):**
   - `ModelRegistry` initializes inside FastAPI's `lifespan` context manager. Combined FP32 weights of the three MVP models (`DenseNet-121`: ~32 MB, `Swin-Tiny`: ~113 MB, `XRV DenseNet-121`: ~32 MB) total **~177 MB on disk** and **< 1.2 GB VRAM** on the RTX 3060 12 GB (leaving >10 GB headroom for activations and OS compositing).
   - Configurable `MODEL_LOAD_STRATEGY=preload|lazy`: `preload` (default on GPU/32 GB RAM) eliminates cold-start latency; `lazy` with LRU eviction (`MAX_LOADED_MODELS=2`) supports constrained CPU environments.
2. **Thread-Safe Grad-CAM Concurrency:**
   - PyTorch backward hooks mutate module hook lists and retain activation buffers during `GradCAMPlusPlus.__call__`. Concurrent async requests sharing one model instance would race and corrupt gradients.
   - **Design:** Protect each registered model with a dedicated **`asyncio.Lock`** and offload blocking PyTorch forward/backward computation via `starlette.concurrency.run_in_threadpool` onto a bounded `ThreadPoolExecutor(max_workers=2)`. Thus, `Swin-Tiny` and `DenseNet-121` can even serve separate users concurrently without blocking FastAPI's async event loop.
3. **Latency Budget & `explain_classes` Optimization:**
   - Computing Grad-CAM++ requires one backward pass per target pathology. Defaulting `explain_classes="positive_or_top1"` runs backward passes only for pathologies above threshold (plus the top-1 highest probability class if all are negative, typically 1–2 passes), while `explain_classes="all"` computes all 5 maps for full exploratory inspection.

| Pipeline Stage | RTX 3060 12 GB (GPU) | Ryzen 5 5600 (CPU Fallback) |
| :--- | :---: | :---: |
| Image Decode, Magic-Byte Check & OOD Heuristics | ~10–15 ms | ~10–15 ms |
| Preprocessing + Forward Pass + Platt Calibration | ~15–25 ms | ~120–250 ms |
| Grad-CAM++ (`positive_or_top1`: 1–2 passes) + RGBA PNG | ~60–140 ms | ~700–1,400 ms |
| Grad-CAM++ (`all`: 5 passes) + RGBA PNG | ~220–320 ms | ~1,800–3,200 ms |
| Deterministic Description & Zone Extraction | < 5 ms | < 5 ms |
| **Total End-to-End Target (Default Mode)** | **~90–190 ms (< 300 ms SLA)** | **~0.9–1.7 s (< 2.5 s SLA)** |

4. **Memory & Upload Guardrails:**
   - Enforce `MAX_UPLOAD_BYTES = 15 * 1024 * 1024` (15 MB) while streaming `UploadFile` chunks before decoding.
   - Set `PIL.Image.MAX_IMAGE_PIXELS = 16_777_216` (4096x4096) to prevent decompression bomb attacks; reject images smaller than `64x64` px.
   - Run `torch.cuda.empty_cache()` only on OOM recovery or model eviction (never per request, to avoid allocator stalls).

---

## 6. API Specification & Data Contracts

### 6.1 API Request Lifecycle Diagram

```mermaid
sequenceDiagram
    autonumber
    participant Client as "Browser (Next.js)"
    participant Router as "FastAPI /api/v1/analyze"
    participant Guard as "ImageValidator & OOD Gate"
    participant Reg as "ModelRegistry (Lock + PyTorch)"
    participant XAI as "Grad-CAM++ & Zone Extractor"
    participant Desc as "DescriptionEngine"

    Client->>Router: "POST multipart/form-data (file, model_id, explain_classes, colormap)"
    Router->>Guard: "Verify size <= 15MB, magic bytes, dimensions >= 64px"
    alt Invalid or Corrupted File
        Guard-->>Client: "400 / 413 / 415 Error JSON + X-Medical-Disclaimer"
    end
    Guard->>Guard: "Run OOD / saturation / entropy heuristics -> quality_warnings"
    Guard->>Reg: "Acquire per-model asyncio.Lock -> run_in_threadpool"
    Reg->>Reg: "Preprocess -> Forward Pass -> Raw Logits -> Platt Calibration"
    Reg->>XAI: "GradCAMPlusPlus backward passes on raw logits -> 512x512 RGBA PNGs + 6 zones"
    XAI-->>Reg: "Release asyncio.Lock"
    Reg->>Desc: "Build structured report from calibrated probs + XAI zones"
    Desc-->>Router: "Structured description + mandatory disclaimer"
    Router-->>Client: "200 OK JSON Response + X-Medical-Disclaimer Header"
```

### 6.2 REST Endpoints Overview

| Method | Path | Purpose | Request Format |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Liveness/readiness, compute device (`cuda`/`cpu`), loaded model IDs, uptime | None |
| `GET` | `/api/v1/models` | Lists available models, backbone specs, target pathologies, and `gold_test_valid` / `internal_test` Macro AUROC | None |
| `POST` | `/api/v1/analyze` | Runs classification, Platt calibration, Grad-CAM++ overlays, OOD checks, and textual description | `multipart/form-data` |
| `POST` | `/api/v1/compare` *(Post-MVP Stretch)* | Deferred post-Phase 5: Runs multiple `model_ids` on one uploaded image for side-by-side comparison | `multipart/form-data` |

### 6.3 Exact Request & Response JSON Contracts

#### 1. `GET /api/v1/health`

```json
{
  "status": "healthy",
  "service_version": "1.0.0",
  "device": "cuda:0",
  "gpu_name": "NVIDIA GeForce RTX 3060",
  "loaded_models": [
    "densenet121_chexpert",
    "swin_tiny_chexpert",
    "xrv_densenet121_chex"
  ],
  "uptime_seconds": 1428.6
}
```

#### 2. `GET /api/v1/models`

```json
{
  "models": [
    {
      "model_id": "densenet121_chexpert",
      "display_name": "DenseNet-121 (Custom Fine-Tuned CNN)",
      "family": "CNN",
      "architecture": "densenet121.ra_in1k",
      "input_size": [224, 224],
      "is_reference": false,
      "is_loaded": true,
      "target_pathologies": [
        "Atelectasis",
        "Cardiomegaly",
        "Consolidation",
        "Edema",
        "Pleural Effusion"
      ],
      "benchmark_metrics": {
        "gold_test_macro_auroc": 0.884,
        "internal_test_macro_auroc": 0.859
      },
      "calibration_method": "platt_scaling",
      "threshold_strategy": "youden_j"
    },
    {
      "model_id": "swin_tiny_chexpert",
      "display_name": "Swin-Tiny (Custom Fine-Tuned ViT)",
      "family": "ViT",
      "architecture": "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
      "input_size": [224, 224],
      "is_reference": false,
      "is_loaded": true,
      "target_pathologies": [
        "Atelectasis",
        "Cardiomegaly",
        "Consolidation",
        "Edema",
        "Pleural Effusion"
      ],
      "benchmark_metrics": {
        "gold_test_macro_auroc": 0.891,
        "internal_test_macro_auroc": 0.867
      },
      "calibration_method": "platt_scaling",
      "threshold_strategy": "youden_j"
    },
    {
      "model_id": "xrv_densenet121_chex",
      "display_name": "TorchXRayVision DenseNet-121 (Medical Reference)",
      "family": "Reference CNN",
      "architecture": "torchxrayvision:densenet121-res224-chex",
      "input_size": [224, 224],
      "is_reference": true,
      "is_loaded": true,
      "target_pathologies": [
        "Atelectasis",
        "Cardiomegaly",
        "Consolidation",
        "Edema",
        "Pleural Effusion"
      ],
      "benchmark_metrics": {
        "gold_test_macro_auroc": 0.876,
        "internal_test_macro_auroc": null
      },
      "calibration_method": "none_raw_sigmoid",
      "threshold_strategy": "xrv_native_op_threshs"
    }
  ],
  "disclaimer": {
    "regulatory_classification": "RESEARCH_AND_EDUCATIONAL_ONLY",
    "message": "Not a certified medical device. Outputs must not be used for clinical diagnosis or treatment."
  }
}
```

#### 3. `POST /api/v1/analyze`
**Form Parameters (`multipart/form-data`):**
- `file` *(required)*: Binary image (`image/png`, `image/jpeg` for MVP; DICOM deferred post-Phase 5).
- `model_id` *(optional, default `"swin_tiny_chexpert"`)*: Registered model ID.
- `explain_classes` *(optional, default `"positive_or_top1"`)*: `"positive_or_top1"` | `"all"` | `"none"`.
- `colormap` *(optional, default `"inferno"`)*: `"inferno"` | `"turbo"` | `"jet"`.
- `description_mode` *(optional, default `"template"`)*: `"template"` *(MVP locked; `"hybrid_llm"` deferred post-Phase 5)*.

**200 OK Response Contract:**

```json
{
  "request_id": "req_8f9c2a41b7e0",
  "timestamp_utc": "2026-12-05T12:45:10.412Z",
  "model_used": {
    "model_id": "swin_tiny_chexpert",
    "display_name": "Swin-Tiny (Custom Fine-Tuned ViT)",
    "family": "ViT",
    "version": "1.0.0"
  },
  "input_metadata": {
    "filename": "sample_frontal_01.png",
    "detected_format": "PNG",
    "original_dimensions": [1024, 1024],
    "processed_dimensions": [224, 224],
    "display_preview_base64": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA...",
    "aspect_ratio": 1.0
  },
  "quality_warnings": [],
  "predictions": [
    {
      "pathology": "Pleural Effusion",
      "raw_logit": 1.642,
      "calibrated_probability": 0.842,
      "threshold": 0.41,
      "is_positive": true,
      "confidence_tier": "HIGH"
    },
    {
      "pathology": "Atelectasis",
      "raw_logit": 0.488,
      "calibrated_probability": 0.619,
      "threshold": 0.46,
      "is_positive": true,
      "confidence_tier": "MODERATE"
    },
    {
      "pathology": "Cardiomegaly",
      "raw_logit": -0.312,
      "calibrated_probability": 0.391,
      "threshold": 0.44,
      "is_positive": false,
      "confidence_tier": "BORDERLINE"
    },
    {
      "pathology": "Edema",
      "raw_logit": -1.415,
      "calibrated_probability": 0.184,
      "threshold": 0.42,
      "is_positive": false,
      "confidence_tier": "LOW"
    },
    {
      "pathology": "Consolidation",
      "raw_logit": -1.982,
      "calibrated_probability": 0.112,
      "threshold": 0.43,
      "is_positive": false,
      "confidence_tier": "LOW"
    }
  ],
  "explainability": {
    "method": "GradCAMPlusPlus",
    "colormap": "inferno",
    "overlay_resolution": [512, 512],
    "heatmaps": {
      "Pleural Effusion": {
        "heatmap_rgba_base64": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA...",
        "spatial_zones": ["Right Lower Zone"],
        "peak_activation_coords": [0.27, 0.81],
        "mean_activation": 0.24
      },
      "Atelectasis": {
        "heatmap_rgba_base64": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA...",
        "spatial_zones": ["Right Lower Zone", "Right Mid Zone"],
        "peak_activation_coords": [0.31, 0.72],
        "mean_activation": 0.19
      }
    }
  },
  "description": {
    "generator_mode": "template",
    "summary": "Automated research analysis (Swin-Tiny ViT) identified 2 target finding(s) exceeding calibrated operating thresholds: Pleural Effusion and Atelectasis.",
    "findings": [
      "Pleural Effusion: High calibrated confidence (84.2%, threshold 41.0%); Grad-CAM++ attention concentrated in the Right Lower Zone.",
      "Atelectasis: Moderate calibrated confidence (61.9%, threshold 46.0%); Grad-CAM++ attention concentrated in the Right Lower Zone and Right Mid Zone.",
      "Cardiomegaly: Borderline signal (39.1%, below threshold 44.0%); warrants visual correlation without exceeding operating point.",
      "Edema (18.4%) and Consolidation (11.2%): Low calibrated confidence below operating thresholds."
    ],
    "impression": "Pattern most consistent with right basal pleural fluid and adjacent basal parenchymal volume loss within the 5-pathology research scope.",
    "limitations_notice": "RESEARCH & EDUCATIONAL USE ONLY: This automated summary reflects statistical model outputs across five predefined thoracic classes and is not a clinical radiology report."
  },
  "inference_metadata": {
    "device": "cuda:0",
    "total_latency_ms": 148.3,
    "preprocessing_ms": 12.4,
    "forward_pass_ms": 19.8,
    "gradcam_ms": 113.2,
    "description_ms": 2.9
  },
  "disclaimer": {
    "regulatory_classification": "RESEARCH_AND_EDUCATIONAL_ONLY",
    "title": "Non-Diagnostic Research Output",
    "message": "This analysis is generated by an experimental neural network for research and educational purposes only. It is not a certified medical device and must not be used for clinical diagnosis or patient care."
  }
}
```

#### 4. Standardized Error Response Contract

```json
{
  "error": {
    "code": "UNSUPPORTED_FORMAT",
    "message": "Uploaded file signature does not match a supported PNG or JPEG radiograph.",
    "request_id": "req_41a9c0e1d302",
    "details": {
      "detected_mime": "application/pdf",
      "supported_formats": ["PNG", "JPEG"]
    }
  },
  "disclaimer": {
    "regulatory_classification": "RESEARCH_AND_EDUCATIONAL_ONLY",
    "message": "Not a certified medical device."
  }
}
```

### 6.4 Error Handling & Out-of-Distribution (OOD) Validation Matrix

| HTTP Status | Error Code | Trigger Condition | System Action |
| :---: | :--- | :--- | :--- |
| `400` | `CORRUPTED_IMAGE` | Truncated stream, failed `Pillow.Image.verify()`, or pixel array NaN/Inf | Reject cleanly without passing to model |
| `400` | `IMAGE_TOO_SMALL` | Width or height `< 64 px` | Reject before spatial padding |
| `413` | `FILE_SIZE_EXCEEDED` | Multipart payload `> 15 MB` | Abort stream read early |
| `415` | `UNSUPPORTED_FORMAT` | Magic bytes fail PNG/JPEG (or DICOM when enabled) signature verification | Reject regardless of filename extension |
| `422` | `UNKNOWN_MODEL_ID` | Unregistered `model_id` or invalid enum (`colormap`, `explain_classes`) | Return valid model IDs in `details` |
| `503` | `MODEL_NOT_LOADED` | Model loading failed or GPU unavailable under strict `cuda` mode | Prompt retry or alternative model |
| `504` | `INFERENCE_TIMEOUT` | Inference execution exceeds configured `30 s` ceiling | Cancel task and release lock |

#### Non-Blocking OOD / Quality Warnings (`200 OK` + `quality_warnings[]`)
To prevent misleading confident outputs on non-chest photos (e.g., natural photos, memes, blank frames) while avoiding false rejections of legitimate atypical radiographs, fast pre-inference heuristics emit structured warning objects (`code`, `severity`, `message`):
- `COLOR_IMAGE_DETECTED`: Mean HSV saturation `> 0.12` or max inter-channel RGB difference `> 15` (true radiographs are achromatic; triggers amber OOD warning banner in UI).
- `SUSPECTED_NON_CXR_OOD`: Extreme aspect ratio (`width/height < 0.55` or `> 1.80`), near-zero Shannon intensity entropy (`< 2.5` bits — flat/corrupted frame), or clipped uniform border `> 40%` white.
- `LOW_RESOLUTION`: Original shorter dimension `< 200 px` (upscaling blurs fine interstitial markings).
- *(Stretch Goal):* Lightweight MobileNetV3 binary CXR-vs-Non-CXR gate trained on CheXpert vs. ImageNet/RadImageNet non-CXR subsets.

---

## 7. Frontend UX/UI Specification

### 7.1 Visual Design & Ergonomics
- **Dark-Mode-First Radiology Palette:** Deep slate background (`#0B1120`) and dark card surfaces (`#111827`) preserve grayscale contrast sensitivity around the radiograph without white-screen glare.
- **Colorblind-Safe Semantics:** Use `inferno` heatmaps (black -> purple -> orange -> yellow) paired with distinct status badges (`Above Threshold`, `Borderline`, `Below Threshold`) combining color, icon, and numeric probability text.
- **Responsive Layout:** Split 2-column workstation (`1280px+`) collapsing cleanly into a single vertical stack on tablets/mobile.

### 7.2 Step-by-Step User Flow
1. **Landing & Session Consent:** User opens `/` -> sees sticky non-dismissible Disclaimer Banner -> first visit triggers `DisclaimerConsentModal` (`I Understand — Enter Research Workspace`, stored in `sessionStorage`).
2. **Image Selection:** User drops a PNG/JPEG file into `XRayDropzone` **or** clicks one of **3 bundled de-identified sample chest X-rays** (e.g., *Normal Baseline*, *Right Pleural Effusion*, *Cardiomegaly & Edema*) for instant zero-friction evaluation during live demos.
3. **Model Selection & Analysis:** Default model (`Swin-Tiny ViT`) executes `POST /api/v1/analyze`. Switching tabs in `ModelSelector` (`DenseNet-121 CNN` / `Swin-Tiny ViT` / `TorchXRayVision Reference`) immediately re-submits the client-cached `File` object and updates predictions, heatmaps, and description.
4. **Interactive Inspection:** User clicks any pathology pill (`Pleural Effusion`, `Atelectasis`, etc.) to inspect its Grad-CAM++ overlay, drags the opacity slider (`0%–100%`), toggles the 6-zone radiological grid (`R` on viewer-left, `L` on viewer-right), inspects calibrated confidence bars relative to Youden thresholds, and reads or copies the structured summary.

### 7.3 Desktop Dashboard Layout Wireframe

```text
+---------------------------------------------------------------------------------------------------+
| [!] RESEARCH & EDUCATIONAL USE ONLY — NOT A CERTIFIED MEDICAL DIAGNOSTIC TOOL                     |
+---------------------------------------------------------------------------------------------------+
| LUNKA CXR Analyzer      Model: [ DenseNet-121 CNN ] [ *Swin-Tiny ViT* ] [ XRV Reference ]         |
+---------------------------------------------------+-----------------------------------------------+
| LEFT COLUMN: RADIOGRAPH & GRAD-CAM++ WORKSPACE    | RIGHT COLUMN: PREDICTIONS & DESCRIPTION       |
|                                                   |                                               |
| +-----------------------------------------------+ | [!] Warning Banner (shown if quality_warnings)|
| | Drag & Drop PNG/JPG  |  Load Sample: [1][2][3]| |                                               |
| +-----------------------------------------------+ | Calibrated Pathology Probabilities (Platt)    |
| | [R]                                       [L] | | Pleural Effusion  [|||||||||||||.|  ] 84.2%   |
| |                                               | | Atelectasis       [||||||||||.    ] 61.9%   |
| |        512x512 Normalized Chest X-Ray         | | Cardiomegaly      [|||||||.       ] 39.1%   |
| |        + Transparent RGBA Grad-CAM++          | | Edema             [|||    .       ] 18.4%   |
| |          Heatmap Overlay                      | | Consolidation     [||     .       ] 11.2%   |
| |                                               | |                 (. = Youden J Threshold)      |
| +-----------------------------------------------+ +-----------------------------------------------+
| | Pathology: (*Effusion*) (Atelectasis) (...)   | | Automated XAI-Grounded Description            |
| | Opacity: [========O===] 65%  [Overlay|Split]  | | Summary: ...                                  |
| | Colormap: [Inferno v]  [x] 6-Zone Grid        | | Findings & Focus:                             |
| +-----------------------------------------------+ |  - Pleural Effusion (84.2%, Right Lower Zone) |
|                                                   |  - Atelectasis (61.9%, Right Lower/Mid Zone)  |
|                                                   | Impression & Limitations: ...  [Copy Report]  |
+---------------------------------------------------+-----------------------------------------------+
| Telemetry: Device cuda:0 | Total: 148 ms (Forward 20 ms / Grad-CAM++ 113 ms) | Req: req_8f9c2a... |
+---------------------------------------------------------------------------------------------------+
```

### 7.4 Frontend Component Specification

| Component Path | Responsibility | Key Props / State & Validation |
| :--- | :--- | :--- |
| `DisclaimerBanner.tsx` | Persistent top non-diagnostic warning banner | Always mounted in `layout.tsx`; zero close button |
| `DisclaimerConsentModal.tsx` | One-time per session acknowledgment + PHI warning | Reads/writes `sessionStorage["lunka_consent_v1"]` |
| `XRayDropzone.tsx` | Drag-and-drop uploader, client size/extension guard (`<=15 MB`), 3 sample buttons | Caches `selectedFile: File` in parent state for seamless model switching |
| `ModelSelector.tsx` | Switches between `densenet121_chexpert`, `swin_tiny_chexpert`, `xrv_densenet121_chex` | Populated dynamically from `GET /api/v1/models`; displays `gold_test_macro_auroc` |
| `OodWarningAlert.tsx` | Renders non-blocking `quality_warnings` (`COLOR_IMAGE_DETECTED`, `SUSPECTED_NON_CXR_OOD`) | High-contrast amber banner above results |
| `GradCamViewer.tsx` | Stacks base X-ray PNG + transparent RGBA heatmap PNG + optional 6-zone SVG overlay + `R`/`L` markers | Local opacity state (`0–100`), `selectedPathology`, `showOriginalOnly`, `showZoneGrid`; on-demand fetch if user clicks an uncomputed class when mode was `positive_or_top1` |
| `ConfidenceChart.tsx` | Horizontal bar chart (`Recharts`) with vertical dashed Youden threshold markers per pathology | Tooltip displays `raw_logit`, `calibrated_probability`, `threshold`, `confidence_tier` |
| `DescriptionPanel.tsx` | Displays `summary`, `findings`, `impression`, `limitations_notice` + Copy-to-Clipboard (with disclaimer) | Visually tags `generator_mode` (`Deterministic XAI Template` vs. `Hybrid`) |
| `InferenceTelemetryBar.tsx` | Displays device, stage latencies, model version, and `request_id` | Read-only status strip |

---

## 8. Repository Structure

```text
c:\DEV\Lunka\
├── docs/
│   ├── PROJECT_DOCUMENTATION.md          # Authoritative architecture & ML blueprint (this file)
│   └── figures/                          # Generated thesis plots (ROC, PR, Reliability, Grad-CAM grids)
├── ml/
│   ├── configs/
│   │   ├── densenet121_chexpert.yaml     # Training, augmentation, uncertainty & AMP config
│   │   ├── swin_tiny_chexpert.yaml
│   │   ├── convnext_tiny_chexpert.yaml   # [POST-MVP STRETCH — DO NOT CREATE IN PHASES 0–5]
│   │   └── eval_benchmark.yaml           # Split paths, calibration & DeLong test settings
│   ├── data/
│   │   ├── raw/                          # [GITIGNORED] CheXpert-v1.0-small extracted files
│   │   └── splits/                       # [TRACKED] Frozen CSVs (train/val/internal_test/gold_test_valid) + SHA256
│   ├── artifacts/
│   │   ├── checkpoints/                  # [GITIGNORED] *.pt trained model weights
│   │   ├── calibration_and_thresholds.json  # [TRACKED] Platt (a, b) & Youden thresholds per model
│   │   └── benchmark_results.json        # [TRACKED] Metrics, 95% CIs & DeLong p-values
│   ├── mlruns/                           # [GITIGNORED] Local MLflow tracking store
│   ├── src/
│   │   ├── __init__.py
│   │   ├── datasets/
│   │   │   ├── chexpert_splits.py        # Frontal filter, patient-grouped stratification & overlap assertions
│   │   │   ├── chexpert_dataset.py       # PyTorch Dataset + uncertainty policy mapping
│   │   │   └── transforms.py             # Aspect-ratio padding + medically valid Albumentations + XRV adapter
│   │   ├── models/
│   │   │   ├── factory.py                # timm & TorchXRayVision unified loader (op_threshs=None)
│   │   │   └── registry_specs.py         # Target pathology definitions & model metadata
│   │   ├── training/
│   │   │   ├── losses.py                 # Clipped pos_weight BCEWithLogitsLoss & masked U-Ignore loss
│   │   │   └── trainer.py                # Two-stage AMP (bfloat16) loop, gradient accum, MLflow & early stopping
│   │   ├── evaluation/
│   │   │   ├── calibration.py            # Platt scaling fitting, ECE, Brier & Youden J threshold solver
│   │   │   ├── metrics.py                # AUROC, PR-AUC, F1, Sens/Spec, 1000x patient bootstrap & DeLong test
│   │   │   └── plots.py                  # Thesis-ready matplotlib/seaborn figures saved to docs/figures/
│   │   ├── xai/
│   │   │   ├── gradcam.py                # GradCAMPlusPlus wrapper, swin_reshape_transform & DenseNet fix
│   │   │   ├── zone_extractor.py         # 6+1 anatomical zone saliency & peak coordinate extraction
│   │   │   └── faithfulness.py           # Insertion/Deletion AUC & Adebayo weight-randomization checks
│   │   └── utils/
│   │       └── reproducibility.py        # Seed locking & hardware diagnostics
│   └── scripts/
│       ├── prepare_splits.py
│       ├── train.py
│       ├── evaluate_benchmark.py
│       └── run_xai_audit.py
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                       # FastAPI factory, lifespan ModelRegistry, CORS & disclaimer middleware
│   │   ├── core/
│   │   │   ├── config.py                 # Pydantic BaseSettings (.env)
│   │   │   ├── constants.py              # Disclaimer strings, magic bytes, OOD thresholds
│   │   │   └── logging.py                # Structured JSON logging with request_id
│   │   ├── api/
│   │   │   └── v1/
│   │   │       ├── router.py
│   │   │       ├── health.py             # GET /api/v1/health
│   │   │       ├── models.py             # GET /api/v1/models
│   │   │       └── analyze.py            # POST /api/v1/analyze
│   │   ├── schemas/
│   │   │   ├── common.py
│   │   │   ├── analyze.py                # Strict Pydantic v2 request/response/error contracts
│   │   │   └── models.py
│   │   └── services/
│   │       ├── image_validator.py        # Magic-byte check, Pillow decode, OOD heuristics
│   │       ├── model_registry.py         # Singleton loader, per-model asyncio.Lock & ThreadPoolExecutor
│   │       ├── inference_service.py      # Orchestrates forward pass, Platt calibration, Grad-CAM++ RGBA
│   │       └── description_service.py    # BaseDescriptionGenerator + Deterministic Template (+ Hybrid Stretch)
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/
│   ├── public/
│   │   └── samples/                      # 3 de-identified public frontal CXRs + metadata manifest
│   ├── src/
│   │   ├── app/
│   │   │   ├── layout.tsx                # Root dark theme, DisclaimerBanner, fonts
│   │   │   └── page.tsx                  # Radiology Analysis Workspace page
│   │   ├── components/
│   │   │   ├── DisclaimerBanner.tsx
│   │   │   ├── DisclaimerConsentModal.tsx
│   │   │   ├── XRayDropzone.tsx
│   │   │   ├── ModelSelector.tsx
│   │   │   ├── OodWarningAlert.tsx
│   │   │   ├── GradCamViewer.tsx
│   │   │   ├── ConfidenceChart.tsx
│   │   │   ├── DescriptionPanel.tsx
│   │   │   └── InferenceTelemetryBar.tsx
│   │   ├── lib/
│   │   │   ├── api-client.ts             # Typed fetch wrapper + Zod validation
│   │   │   └── schemas.ts                # Zod schemas mirroring Pydantic API contracts
│   │   └── types/
│   │       └── analysis.ts
│   ├── Dockerfile
│   ├── next.config.ts
│   └── package.json
├── tests/
│   ├── ml/
│   │   ├── test_splits_no_leakage.py
│   │   ├── test_transforms_and_labels.py
│   │   └── test_gradcam_shapes.py
│   ├── backend/
│   │   ├── test_health_and_models.py
│   │   ├── test_analyze_validation.py
│   │   └── test_concurrent_gradcam.py
│   └── e2e/
│       └── analyze_flow.spec.ts          # Playwright end-to-end verification
├── .agents/
│   └── skills/                           # Active workspace skills for Phase 0–5 agents
│       ├── ml-pipeline/SKILL.md
│       ├── gradcam-xai/SKILL.md
│       ├── fastapi-inference/SKILL.md
│       └── nextjs-radiology-ui/SKILL.md
├── .env.example
├── .gitignore
├── docker-compose.yml                    # Portable CPU profile
├── docker-compose.gpu.yml                # NVIDIA RTX GPU override profile
└── README.md
```

---

## 9. Phased Implementation Roadmap

Each phase is self-contained with explicit **Deliverables** and **Definition of Done (Verification Criteria)** so AI coding agents can execute and verify sequentially without ambiguity. **MVP Scope Lock applies to all Phases 0–5:** stretch goals (`ConvNeXt-Tiny`, DICOM `.dcm` parsing, `hybrid_llm`, and `/api/v1/compare`) are excluded until explicitly requested post-Phase 5.

### Phase 0: Environment & Repository Bootstrap
- **Goal:** Establish reproducible Python/CUDA, Node.js, MLflow, and test tooling before writing domain code.
- **Deliverables:** Root `.gitignore`, `.env.example`, `ml/pyproject.toml`, `backend/pyproject.toml`, `frontend/package.json` (Next.js + Tailwind + shadcn/ui + Recharts + Zod), `ml/src/utils/reproducibility.py`, initial smoke tests in `tests/`.
- **Definition of Done:**
  1. `uv run python -c "import torch, timm, torchxrayvision, pytorch_grad_cam; assert torch.cuda.is_available()"` passes on RTX 3060.
  2. `uv run pytest -q` executes and passes baseline environment smoke test.
  3. `pnpm --dir frontend build` completes with zero TypeScript or bundler errors.

### Phase 1: Data Engineering & Baseline CNN (`DenseNet-121`)
- **Goal:** Build zero-leakage CheXpert data splits, medically valid preprocessing, and the baseline fine-tuned `DenseNet-121` model.
- **Deliverables:** `ml/src/datasets/{chexpert_splits.py,chexpert_dataset.py,transforms.py}`, `ml/src/models/factory.py`, `ml/src/training/{losses.py,trainer.py}`, `ml/configs/densenet121_chexpert.yaml`, `ml/scripts/{prepare_splits.py,train.py}`, frozen CSV manifests in `ml/data/splits/`, `tests/ml/test_splits_no_leakage.py`, `tests/ml/test_transforms_and_labels.py`.
- **Definition of Done:**
  1. `uv run pytest tests/ml/ -q` passes **100%**, verifying zero patient overlap across all 4 partitions, exact target shape `[B, 3, 224, 224]`, and absence of vertical/horizontal flips.
  2. `densenet121_chexpert` trains cleanly inside RTX 3060 12 GB VRAM without OOM and logs metrics + `best.pt` to `ml/mlruns/`.
  3. Baseline `DenseNet-121` achieves **Macro AUROC >= 0.85** on `gold_test_valid.csv` (and **>= 0.82** on `internal_test_split.csv`).

### Phase 2: ViT (`Swin-Tiny`), Reference Benchmarking, Calibration & XAI
- **Goal:** Train `Swin-Tiny` (plus uncertainty-policy ablation if needed within MVP), implement `TorchXRayVision` reference evaluation (zero `val_split.csv` touch for `xrv_densenet121_chex`), Platt calibration, statistical tests, and verified Grad-CAM++. *(Do not implement `ConvNeXt-Tiny` during Phases 0–5).*
- **Deliverables:** `ml/configs/swin_tiny_chexpert.yaml`, `ml/src/evaluation/{calibration.py,metrics.py,plots.py}`, `ml/src/xai/{gradcam.py,zone_extractor.py,faithfulness.py}`, `ml/scripts/{evaluate_benchmark.py,run_xai_audit.py}`, `ml/artifacts/calibration_and_thresholds.json`, `ml/artifacts/benchmark_results.json`, `tests/ml/test_gradcam_shapes.py`.
- **Definition of Done:**
  1. `uv run pytest tests/ml/test_gradcam_shapes.py -q` verifies non-NaN `[0.0, 1.0]` Grad-CAM++ maps for `DenseNet-121`, `Swin-Tiny` (4D `BHWC` + 3D `BLC`), and `TorchXRayVision` (`op_threshs=None`).
  2. Post-hoc Platt calibration reduces `internal_test_split.csv` ECE relative to uncalibrated logits across all custom models while preserving AUROC identically.
  3. `benchmark_results.json` records per-class/Macro AUROC, PR-AUC, F1, Sensitivity, Specificity, 1,000-bootstrap 95% CIs, and DeLong p-values on `gold_test_valid.csv` and `internal_test_split.csv`.
  4. XAI faithfulness check demonstrates Insertion AUC > random baseline and Deletion AUC < random baseline, and Adebayo randomization degrades SSIM.

### Phase 3: Backend Inference & Explainability API (FastAPI)
- **Goal:** Expose thread-safe, validated, deterministic multi-model inference, Grad-CAM++ RGBA overlays, and XAI-grounded textual descriptions via REST.
- **Deliverables:** Complete `backend/app/` package (`main.py`, `core/`, `api/v1/`, `schemas/`, `services/`), `tests/backend/{test_health_and_models.py,test_analyze_validation.py,test_concurrent_gradcam.py}`.
- **Definition of Done:**
  1. `uv run pytest tests/backend/ -q` passes 100%, including invalid MIME/magic-byte rejections (`415`), size guard (`413`), OOD warning emission (`COLOR_IMAGE_DETECTED`), and a **5-request concurrent `/analyze` stress test** without PyTorch hook race conditions.
  2. Every `/analyze` and `/models` response validates against Pydantic v2 schemas and includes both JSON `disclaimer` and `X-Medical-Disclaimer` HTTP header.
  3. Warm GPU `/analyze` end-to-end latency in `positive_or_top1` mode measures **< 500 ms** on RTX 3060.

### Phase 4: Frontend Radiology Analysis Workspace (Next.js + TypeScript)
- **Goal:** Deliver a responsive, clinical-grade dark UI connecting to FastAPI with interactive Grad-CAM++ inspection and safety guardrails.
- **Deliverables:** Complete `frontend/src/` components, `lib/api-client.ts`, `lib/schemas.ts`, and 3 de-identified public sample CXRs under `frontend/public/samples/`.
- **Definition of Done:**
  1. `pnpm --dir frontend tsc --noEmit`, `pnpm --dir frontend lint`, and `pnpm --dir frontend build` succeed with zero warnings/errors.
  2. Interactive verification confirms: session disclaimer modal gates upload; sample CXR triggers live analysis; model switcher updates predictions/heatmaps; opacity slider updates overlay smoothly without backend calls; OOD amber banner renders on color photos.

### Phase 5: Integration Testing, Dockerization & Thesis Artifacts
- **Goal:** Containerize full stack (CPU & NVIDIA GPU profiles), run Playwright end-to-end tests, and freeze final thesis tables and figures.
- **Deliverables:** `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, `docker-compose.gpu.yml`, `tests/e2e/analyze_flow.spec.ts`, publication figures in `docs/figures/`, root `README.md`.
- **Definition of Done:**
  1. `docker compose up --build -d` starts `backend` and `frontend`, `/api/v1/health` reports healthy, and Playwright `analyze_flow.spec.ts` passes end-to-end (consent -> sample upload -> model switch -> opacity slider -> disclaimer assertion).
  2. `docs/figures/` contains frozen ROC curves, PR curves, Reliability Diagrams (pre/post Platt), and side-by-side CNN vs. ViT Grad-CAM++ comparison grids directly traceable to `benchmark_results.json`.

---

## 10. Risks, Edge Cases & Thesis Defense Readiness

### 10.1 Technical, ML & Clinical Risk Register

| Risk / Edge Case | Category | Severity | Concrete Mitigation Built Into Architecture |
| :--- | :--- | :---: | :--- |
| **Shortcut Learning & Confounders** (portable AP labels, ECG leads, chest tubes correlated with ICU severity) | ML Validity | High | Train/test split at `patient_id` level; inspect Grad-CAM++ overlays quantitatively and qualitatively during thesis audit to verify lung/cardiac focus rather than image corners or chest drains |
| **Single-Institution & Demographic Bias** (Stanford Hospital age/sex/projection skew) | Fairness / Bias | High | Run stratified subgroup evaluation on `internal_test_split.csv` (`Sex`, `Age` brackets, `AP` vs. `PA`) + evaluate zero-shot MIMIC-CXR cross-hospital baseline |
| **RTX 3060 VRAM Exhaustion** (especially on 8 GB card variants) | Hardware | Medium | Default `bfloat16` AMP; explicit `bs=32/accum=2` (6 GB) and `bs=16/accum=4` (3.8 GB) YAML profiles; keep inference models < 1.2 GB VRAM |
| **Concurrent Grad-CAM Backward Hook Race Conditions** | Backend Stability | High | Dedicated `asyncio.Lock` per registered model + `run_in_threadpool` offloading; verified by 5-request concurrency test |
| **Slow CPU Inference on Non-GPU Hosts** | Performance | Medium | Default `explain_classes="positive_or_top1"` (1–2 backward passes instead of 5); `torch.set_num_threads` tuning; < 2.5 s CPU SLA |
| **Pre-Training Leakage Against `TorchXRayVision` CheXpert** | Academic Rigor | Critical | Strictly forbid evaluating or fitting Platt/Youden parameters for `xrv_densenet121_chex` on `val_split.csv` or `internal_test_split.csv`; evaluate XRV-CheX solely on `gold_test_valid.csv` via raw `sigmoid(raw_logits)` + native `op_threshs` |
| **Probability Inflation from `pos_weight`** | Calibration | High | Mandatory per-class Platt scaling fitted on `val_split.csv` + ECE/Brier reporting before vs. after calibration |
| **Non-X-Ray Uploads & `MONOCHROME1` DICOM Polarity** | Input Edge Case | Medium | Magic-byte validation + HSV saturation/entropy/aspect OOD warnings; DICOM `PhotometricInterpretation` inversion in Stretch Phase |
| **Misuse as Certified Clinical Tool / PHI Upload** | Legal / Ethical | Critical | 4-layer non-diagnostic enforcement (API payload + header, sticky UI banner, consent modal, stateless in-memory image handling) |

### 10.2 Anticipated Thesis Committee Questions & Architecture-Backed Answers

1. **Why choose `CheXpert-v1.0-small` over `MIMIC-CXR`?**
   `CheXpert-v1.0-small` (~11.5 GB) eliminates disk/I/O bottlenecks on a single RTX 3060 + 32 GB RAM workstation, avoids multi-week PhysioNet CITI credentialing delays, provides a clean 3-radiologist-consensus validation split (`valid.csv`), and aligns directly with `TorchXRayVision`'s CheXpert benchmark. Cross-institutional generalization is still quantified cleanly via zero-shot `xrv:densenet121-res224-mimic_ch`.
2. **How do you guarantee zero data leakage—both internally and when benchmarking against `TorchXRayVision`?**
   Internal splits partition strictly by `patient_id` (80/10/10) with programmatic disjointness assertions and frozen SHA-256 manifests. Because `TorchXRayVision`'s `densenet121-res224-chex` was trained on Stanford's `train.csv`, we **never evaluate or fit Platt/Youden parameters** for it on `val_split.csv` or `internal_test_split.csv`; instead, it is evaluated solely on Stanford's untouched radiologist-annotated `valid.csv` (`gold_test_valid.csv`) using pure `sigmoid(raw_logits)` and native `op_threshs`. Meanwhile, `internal_test_split.csv` (~19,100 images) provides the primary statistical power for paired DeLong testing between our custom models and zero-shot `xrv_densenet121_mimic`, since `N = 202` on `gold_test_valid.csv` is underpowered for small AUROC differences.
3. **Why use class-specific uncertainty (`-1`) handling instead of discarding uncertain cases (`U-Ignore`)?**
   Clinical hedging reflects pathology-specific ambiguity: *"possible atelectasis/edema"* correlates strongly with positive expert consensus, whereas *"atelectasis vs. consolidation"* typically resolves against consolidation (Irvin et al., 2019). Combining class-specific `U-Ones`/`U-Zeros` with Label Smoothing Regularization (`0.80` / `0.15`) preserves ~15–25% more training signal while preventing overconfident logits—and is verified directly against `U-Zeros` and `U-Ignore` in our thesis ablation.
4. **Why compare `DenseNet-121` against `Swin-Tiny` rather than vanilla `ViT-Base`?**
   Vanilla `ViT-Base` (86.6M params, single-scale `16x16` patches) lacks hierarchical spatial resolution for fine pulmonary markings and overfits/slows down on an RTX 3060 12 GB. `Swin-Tiny` (28.3M params) builds a multi-scale `56x56 -> 7x7` hierarchy via shifted windows, enabling direct evaluation of self-attention vs. convolutional inductive bias (and exact ~28M parameter parity if paired with `ConvNeXt-Tiny`).
5. **Why are horizontal and vertical flips excluded from data augmentation?**
   Vertical flips invert gravity-dependent anatomy (pleural effusions and diaphragms). Horizontal flips invert cardiac situs (creating artificial dextrocardia in >99.98% levocardia populations), corrupting `Cardiomegaly` localization and invalidating anatomical `Right`/`Left` lung zone reporting.
6. **How do you prove Grad-CAM++ heatmaps are faithful explanations rather than misleading edge detectors?**
   First, we fix architecture-specific technical traps (avoiding `DenseNet`'s in-place ReLU hook crash and handling `timm >= 1.0` Swin's 4D `BHWC` layout). Second, we run quantitative **Insertion/Deletion AUC** tests and **Adebayo et al. cascading parameter-randomization sanity checks** on `gold_test_valid.csv`.
7. **Why use an XAI-grounded deterministic template engine instead of a Multimodal LLM for image descriptions?**
   General-purpose VLMs risk clinical hallucinations, add 3–8 s latency or 4–6 GB VRAM pressure, and introduce external PHI egress risks if cloud-hosted. A deterministic template engine grounded in Platt-calibrated probabilities and Grad-CAM++ 6-zone activations is <5 ms, 100% auditable, hallucination-free, and strictly bounded to our validated 5-class scope—while remaining cleanly extensible via our `BaseDescriptionGenerator` strategy interface.
8. **Why do you perform Platt scaling if AUROC does not change?**
   Ranking accuracy (AUROC) does not guarantee trustworthy probability estimates—especially when `BCEWithLogitsLoss(pos_weight)` shifts log-odds upward. Platt scaling preserves AUROC identically while calibrating predicted probabilities toward true empirical frequencies (verified by ECE and Brier Score reduction), making displayed confidence percentages and Youden operating thresholds interpretable for educational users.
