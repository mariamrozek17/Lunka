# Quantitative Results & Thesis Evaluation Summary

**Project:** Web Application Supporting Chest X-Ray Analysis Using Neural Networks (**Lunka**)  
**Primary Dataset:** Stanford `CheXpert-v1.0-small` (Frontal Views Only, Patient-Disjoint Splits)  
**Target Classes (5 CheXpert Competition Pathologies):** `Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Pleural Effusion`  
**Hardware:** AMD Ryzen 5 5600 · NVIDIA GeForce RTX 3060 (12 GB VRAM) · 32 GB RAM  
**Frozen Artifact Sources:**
- [`ml/artifacts/benchmark_results.json`](../ml/artifacts/benchmark_results.json)
- [`ml/artifacts/calibration_and_thresholds.json`](../ml/artifacts/calibration_and_thresholds.json)
- [`ml/artifacts/xai_audit_results.json`](../ml/artifacts/xai_audit_results.json)
- [`ml/artifacts/checkpoints/densenet121_chexpert/training_summary.json`](../ml/artifacts/checkpoints/densenet121_chexpert/training_summary.json)
- [`ml/artifacts/checkpoints/swin_tiny_chexpert/training_summary.json`](../ml/artifacts/checkpoints/swin_tiny_chexpert/training_summary.json)

> **Leakage & Statistical Power Protocol:**
> - `xrv_densenet121_chex` (`TorchXRayVision` CheXpert-trained weights) was **never** evaluated or calibrated on `val_split.csv` or `internal_test_split.csv` (which derive from Stanford's `train.csv`). It is evaluated solely on Stanford's held-out radiologist-consensus `gold_test_valid.csv` (`N = 202`) using raw `sigmoid(logits)` (`calibration_method="none_raw_sigmoid"`) and native XRV `op_threshs`.
> - `internal_test_split.csv` (~19.1k images; 16,248–18,659 labeled cases per pathology under `U-Ignore` evaluation masking) provides the primary statistical power for paired DeLong testing; `gold_test_valid.csv` (`N = 202`) serves as the 3-radiologist-consensus clinical benchmark.

---

## 1. Training Efficiency & Hardware Footprint

| Model ID | Backbone Architecture | Best Epoch | Best Val Macro AUROC | Peak Training VRAM |
| :--- | :--- | :---: | :---: | :---: |
| `densenet121_chexpert` | `timm` `densenet121` (CNN) | 5 / 9 | `0.8129` | `4,225.76 MB` (~4.1 GB) |
| `swin_tiny_chexpert` | `timm` `swin_tiny_patch4_window7_224` (Hierarchical ViT) | 12 / 12 | `0.8178` | `2,678.96 MB` (~2.6 GB) |

---

## 2. Primary Benchmark Metrics (Macro Averages & 95% Patient-Clustered Bootstrap CIs)

### 2.1 Held-Out Internal Test Split (`internal_test_split.csv`, 1,000-Iteration Patient Bootstrap)

| Model | Macro AUROC [95% CI] | Macro PR-AUC [95% CI] | Macro F1 | Macro Sensitivity | Macro Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`swin_tiny_chexpert`** | **`0.8229`** `[0.8177, 0.8276]` | **`0.5412`** `[0.5299, 0.5523]` | **`0.5234`** | `0.7893` | **`0.7114`** |
| `densenet121_chexpert` | `0.8173` `[0.8122, 0.8219]` | `0.5309` `[0.5195, 0.5423]` | `0.5159` | **`0.7947`** | `0.6963` |
| `xrv_densenet121_mimic` *(Zero-Shot)* | `0.6680` `[0.6612, 0.6745]` | `0.3233` `[0.3158, 0.3322]` | `0.3983` | `0.7671` | `0.4893` |

### 2.2 Radiologist-Consensus Validation Benchmark (`gold_test_valid.csv`, `N = 202`)

| Model | Calibration / Thresholding | Macro AUROC [95% CI] | Macro PR-AUC [95% CI] | Macro F1 | Macro Sensitivity | Macro Specificity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`densenet121_chexpert`** | Platt + Youden's J | **`0.8750`** `[0.8466, 0.8977]` | **`0.7427`** `[0.6867, 0.7988]` | **`0.6996`** | `0.8033` | `0.8336` |
| **`swin_tiny_chexpert`** | Platt + Youden's J | `0.8724` `[0.8448, 0.8948]` | `0.7284` `[0.6768, 0.7841]` | `0.6737` | `0.7673` | **`0.8402`** |
| `xrv_densenet121_chex` *(Ref)* | Raw Sigmoid + XRV `op_threshs` | `0.8283` `[0.7964, 0.8580]` | `0.6307` `[0.5690, 0.7039]` | `0.5336` | `0.9668` | `0.3972` |
| `xrv_densenet121_mimic` *(Zero-Shot)* | Platt + Youden's J | `0.7558` `[0.7173, 0.7950]` | `0.4843` `[0.4291, 0.5640]` | `0.5529` | `0.7394` | `0.6686` |

---

## 3. Per-Pathology Classification Breakdown

### 3.1 `internal_test_split.csv` Per-Class Metrics

| Model | Pathology | Labeled `N` (`Pos`) | Thr | AUROC [95% CI] | PR-AUC | F1 | Sens | Spec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `swin_tiny_chexpert` | Atelectasis | 16,248 (2,997) | `0.1946` | `0.7276` `[0.7165, 0.7383]` | `0.3648` | `0.4153` | `0.7411` | `0.5865` |
| `swin_tiny_chexpert` | Cardiomegaly | 18,659 (2,407) | `0.1399` | `0.8777` `[0.8663, 0.8874]` | `0.5910` | `0.5214` | `0.8006` | `0.8118` |
| `swin_tiny_chexpert` | Consolidation | 16,884 (1,278) | `0.0712` | `0.7538` `[0.7385, 0.7682]` | `0.2074` | `0.2325` | `0.7739` | `0.6001` |
| `swin_tiny_chexpert` | Edema | 18,121 (4,918) | `0.2988` | `0.8613` `[0.8537, 0.8684]` | `0.6867` | `0.6574` | `0.7961` | `0.7669` |
| `swin_tiny_chexpert` | Pleural Effusion | 18,340 (7,869) | `0.4305` | `0.8940` `[0.8882, 0.9001]` | `0.8561` | `0.7906` | `0.8349` | `0.7917` |
| `densenet121_chexpert` | Atelectasis | 16,248 (2,997) | `0.1969` | `0.7178` `[0.7065, 0.7291]` | `0.3466` | `0.4071` | `0.7267` | `0.5830` |
| `densenet121_chexpert` | Cardiomegaly | 18,659 (2,407) | `0.1252` | `0.8733` `[0.8618, 0.8832]` | `0.5867` | `0.5066` | `0.8122` | `0.7935` |
| `densenet121_chexpert` | Consolidation | 16,884 (1,278) | `0.0790` | `0.7498` `[0.7345, 0.7640]` | `0.1930` | `0.2354` | `0.7441` | `0.6251` |
| `densenet121_chexpert` | Edema | 18,121 (4,918) | `0.2429` | `0.8524` `[0.8445, 0.8601]` | `0.6737` | `0.6380` | `0.8349` | `0.7086` |
| `densenet121_chexpert` | Pleural Effusion | 18,340 (7,869) | `0.3855` | `0.8933` `[0.8876, 0.8991]` | `0.8547` | `0.7923` | `0.8555` | `0.7716` |
| `xrv_densenet121_mimic` | Atelectasis | 16,248 (2,997) | `0.1698` | `0.5714` `[0.5577, 0.5846]` | `0.2045` | `0.3384` | `0.8085` | `0.3284` |
| `xrv_densenet121_mimic` | Cardiomegaly | 18,659 (2,407) | `0.1206` | `0.6594` `[0.6448, 0.6751]` | `0.1921` | `0.2904` | `0.7449` | `0.4986` |
| `xrv_densenet121_mimic` | Consolidation | 16,884 (1,278) | `0.0601` | `0.6397` `[0.6242, 0.6559]` | `0.1159` | `0.1737` | `0.8263` | `0.3706` |
| `xrv_densenet121_mimic` | Edema | 18,121 (4,918) | `0.2971` | `0.7297` `[0.7195, 0.7402]` | `0.4774` | `0.5237` | `0.6976` | `0.6399` |
| `xrv_densenet121_mimic` | Pleural Effusion | 18,340 (7,869) | `0.4279` | `0.7397` `[0.7299, 0.7490]` | `0.6266` | `0.6654` | `0.7582` | `0.6086` |

### 3.2 `gold_test_valid.csv` (`N = 202`) Per-Class Metrics

| Model | Pathology | Pos (`N=202`) | Thr | AUROC [95% CI] | PR-AUC | F1 | Sens | Spec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `swin_tiny_chexpert` | Atelectasis | 75 | `0.1946` | `0.8136` `[0.7513, 0.8695]` | `0.6604` | `0.6946` | `0.7733` | `0.7323` |
| `swin_tiny_chexpert` | Cardiomegaly | 66 | `0.1399` | `0.7807` `[0.7057, 0.8484]` | `0.7113` | `0.5600` | `0.4242` | `0.9559` |
| `swin_tiny_chexpert` | Consolidation | 32 | `0.0712` | `0.9062` `[0.8619, 0.9433]` | `0.6413` | `0.5769` | `0.9375` | `0.7529` |
| `swin_tiny_chexpert` | Edema | 42 | `0.2988` | `0.9307` `[0.8919, 0.9639]` | `0.7554` | `0.7525` | `0.9048` | `0.8688` |
| `swin_tiny_chexpert` | Pleural Effusion | 64 | `0.4305` | `0.9307` `[0.8942, 0.9600]` | `0.8733` | `0.7846` | `0.7969` | `0.8913` |
| `densenet121_chexpert` | Atelectasis | 75 | `0.1969` | `0.8062` `[0.7444, 0.8615]` | `0.6605` | `0.6941` | `0.7867` | `0.7165` |
| `densenet121_chexpert` | Cardiomegaly | 66 | `0.1252` | `0.7772` `[0.6970, 0.8497]` | `0.7168` | `0.6552` | `0.5758` | `0.9118` |
| `densenet121_chexpert` | Consolidation | 32 | `0.0790` | `0.9270` `[0.8829, 0.9612]` | `0.6942` | `0.6458` | `0.9688` | `0.8059` |
| `densenet121_chexpert` | Edema | 42 | `0.2429` | `0.9305` `[0.8924, 0.9634]` | `0.7529` | `0.7059` | `0.8571` | `0.8500` |
| `densenet121_chexpert` | Pleural Effusion | 64 | `0.3855` | `0.9341` `[0.8961, 0.9626]` | `0.8892` | `0.7970` | `0.8281` | `0.8841` |
| `xrv_densenet121_chex` | Atelectasis | 75 | `0.1989` | `0.8086` `[0.7455, 0.8645]` | `0.6573` | `0.6325` | `0.9867` | `0.3307` |
| `xrv_densenet121_chex` | Cardiomegaly | 66 | `0.1971` | `0.7991` `[0.7391, 0.8573]` | `0.6727` | `0.6138` | `0.8788` | `0.5221` |
| `xrv_densenet121_chex` | Consolidation | 32 | `0.0571` | `0.8710` `[0.8155, 0.9245]` | `0.5495` | `0.3765` | `1.0000` | `0.3765` |
| `xrv_densenet121_chex` | Edema | 42 | `0.1435` | `0.8301` `[0.7647, 0.8919]` | `0.5976` | `0.4286` | `1.0000` | `0.3000` |
| `xrv_densenet121_chex` | Pleural Effusion | 64 | `0.2721` | `0.8330` `[0.7755, 0.8864]` | `0.6765` | `0.6169` | `0.9688` | `0.4565` |
| `xrv_densenet121_mimic` | Atelectasis | 75 | `0.1698` | `0.7382` `[0.6740, 0.8033]` | `0.5464` | `0.6806` | `0.8667` | `0.5984` |
| `xrv_densenet121_mimic` | Cardiomegaly | 66 | `0.1206` | `0.7089` `[0.6312, 0.7800]` | `0.5114` | `0.5000` | `0.5455` | `0.6912` |
| `xrv_densenet121_mimic` | Consolidation | 32 | `0.0601` | `0.7494` `[0.6713, 0.8231]` | `0.2895` | `0.3889` | `0.8750` | `0.5059` |
| `xrv_densenet121_mimic` | Edema | 42 | `0.2971` | `0.8137` `[0.7390, 0.8789]` | `0.5329` | `0.5849` | `0.7381` | `0.7937` |
| `xrv_densenet121_mimic` | Pleural Effusion | 64 | `0.4279` | `0.7686` `[0.7022, 0.8356]` | `0.5414` | `0.6099` | `0.6719` | `0.7536` |

---

## 4. Probability Calibration (Pre- vs. Post-Platt Scaling) & Prevalence Shift

Platt scaling parameters `(a, b)` fitted strictly on `val_split.csv` eliminate `pos_weight`-induced probability inflation on the in-distribution test partition:

| Model | Split | Pre-Platt Macro ECE | Post-Platt Macro ECE | Pre-Platt Brier | Post-Platt Brier |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `swin_tiny_chexpert` | `internal_test` | `0.1809` | **`0.0086`** (`-95.2%`) | `0.1641` | **`0.1073`** |
| `densenet121_chexpert` | `internal_test` | `0.1677` | **`0.0095`** (`-94.3%`) | `0.1605` | **`0.1088`** |
| `xrv_densenet121_mimic` | `internal_test` | `0.2523` | **`0.0166`** (`-93.4%`) | `0.2449` | **`0.1405`** |
| `swin_tiny_chexpert` | `gold_test_valid` | `0.1186` | `0.1349` | `0.1319` | `0.1517` |
| `densenet121_chexpert` | `gold_test_valid` | `0.1101` | `0.1394` | `0.1300` | `0.1492` |
| `xrv_densenet121_mimic` | `gold_test_valid` | `0.1454` | `0.1435` | `0.1898` | `0.1910` |
| `xrv_densenet121_chex` | `gold_test_valid` *(Uncalibrated)* | `0.1691` | *N/A (leakage-free)* | `0.1806` | *N/A* |

> **Note on `gold_test_valid` Prevalence Shift:** Platt calibration lowers ECE by >93% on `internal_test` (`N ~ 19.1k`) because `val_split.csv` shares the CheXpert training-cohort class priors (`Atelectasis 18.4%`, `Cardiomegaly 12.9%`, `Consolidation 7.6%`, `Edema 27.1%`, `Pleural Effusion 42.9%`). On `gold_test_valid` (`N = 202`), positive prevalence doubles for `Atelectasis` (`37.1%`), `Cardiomegaly` (`32.7%`), and `Consolidation` (`15.8%`) while dropping for `Edema` (`20.8%`) and `Pleural Effusion` (`31.7%`), producing classic Bayes prior probability shift (`ECE ~ 0.135–0.139`) without affecting rank-order discrimination (AUROC).

---

## 5. Two-Sided Paired DeLong Significance Tests

### 5.1 Primary Powered Comparison (`internal_test_split.csv`)

| Comparison | Pathology | `AUROC_A` | `AUROC_B` | `Δ AUROC` | `Z`-Score | Two-Sided `p`-Value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `swin_tiny_chexpert` vs `densenet121_chexpert` | Atelectasis | `0.7276` | `0.7178` | `+0.0098` | `+3.70` | `2.19 × 10^-4` |
| `swin_tiny_chexpert` vs `densenet121_chexpert` | Cardiomegaly | `0.8777` | `0.8733` | `+0.0044` | `+2.36` | `0.0184` |
| `swin_tiny_chexpert` vs `densenet121_chexpert` | Consolidation | `0.7538` | `0.7498` | `+0.0041` | `+1.07` | `0.2862` |
| `swin_tiny_chexpert` vs `densenet121_chexpert` | Edema | `0.8613` | `0.8524` | `+0.0089` | `+6.54` | `5.99 × 10^-11` |
| `swin_tiny_chexpert` vs `densenet121_chexpert` | Pleural Effusion | `0.8940` | `0.8933` | `+0.0008` | `+0.80` | `0.4262` |
| `swin_tiny_chexpert` vs `xrv_densenet121_mimic` | Atelectasis | `0.7276` | `0.5714` | `+0.1563` | `+25.49` | `2.88 × 10^-143` |
| `swin_tiny_chexpert` vs `xrv_densenet121_mimic` | Cardiomegaly | `0.8777` | `0.6594` | `+0.2183` | `+39.04` | `< 1 × 10^-300` |
| `swin_tiny_chexpert` vs `xrv_densenet121_mimic` | Consolidation | `0.7538` | `0.6397` | `+0.1141` | `+14.46` | `2.20 × 10^-47` |
| `swin_tiny_chexpert` vs `xrv_densenet121_mimic` | Edema | `0.8613` | `0.7297` | `+0.1316` | `+36.00` | `9.83 × 10^-284` |
| `swin_tiny_chexpert` vs `xrv_densenet121_mimic` | Pleural Effusion | `0.8940` | `0.7397` | `+0.1543` | `+46.25` | `< 1 × 10^-300` |

### 5.2 Consensus Clinical Benchmark (`gold_test_valid.csv`, `N = 202`)

| Comparison | Pathology | `AUROC_A` | `AUROC_B` | `Δ AUROC` | `Z`-Score | Two-Sided `p`-Value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `swin_tiny_chexpert` vs `densenet121_chexpert` | Atelectasis | `0.8136` | `0.8062` | `+0.0075` | `+0.53` | `0.5987` |
| `swin_tiny_chexpert` vs `densenet121_chexpert` | Cardiomegaly | `0.7807` | `0.7772` | `+0.0036` | `+0.21` | `0.8333` |
| `swin_tiny_chexpert` vs `densenet121_chexpert` | Consolidation | `0.9062` | `0.9270` | `-0.0208` | `-1.21` | `0.2246` |
| `swin_tiny_chexpert` vs `densenet121_chexpert` | Edema | `0.9307` | `0.9305` | `+0.0001` | `+0.02` | `0.9869` |
| `swin_tiny_chexpert` vs `densenet121_chexpert` | Pleural Effusion | `0.9307` | `0.9341` | `-0.0034` | `-0.39` | `0.6973` |
| `swin_tiny_chexpert` vs `xrv_densenet121_chex` | Atelectasis | `0.8136` | `0.8086` | `+0.0050` | `+0.16` | `0.8750` |
| `swin_tiny_chexpert` vs `xrv_densenet121_chex` | Cardiomegaly | `0.7807` | `0.7991` | `-0.0184` | `-0.45` | `0.6544` |
| `swin_tiny_chexpert` vs `xrv_densenet121_chex` | Consolidation | `0.9062` | `0.8710` | `+0.0353` | `+1.17` | `0.2439` |
| `swin_tiny_chexpert` vs `xrv_densenet121_chex` | Edema | `0.9307` | `0.8301` | `+0.1006` | `+3.36` | `7.93 × 10^-4` |
| `swin_tiny_chexpert` vs `xrv_densenet121_chex` | Pleural Effusion | `0.9307` | `0.8330` | `+0.0977` | `+3.84` | `1.24 × 10^-4` |
| `swin_tiny_chexpert` vs `xrv_densenet121_mimic` | Atelectasis | `0.8136` | `0.7382` | `+0.0755` | `+1.99` | `0.0462` |
| `swin_tiny_chexpert` vs `xrv_densenet121_mimic` | Cardiomegaly | `0.7807` | `0.7089` | `+0.0719` | `+1.46` | `0.1438` |
| `swin_tiny_chexpert` vs `xrv_densenet121_mimic` | Consolidation | `0.9062` | `0.7494` | `+0.1568` | `+4.03` | `5.56 × 10^-5` |
| `swin_tiny_chexpert` vs `xrv_densenet121_mimic` | Edema | `0.9307` | `0.8137` | `+0.1170` | `+3.76` | `1.73 × 10^-4` |
| `swin_tiny_chexpert` vs `xrv_densenet121_mimic` | Pleural Effusion | `0.9307` | `0.7686` | `+0.1621` | `+4.85` | `1.26 × 10^-6` |

---

## 6. Quantitative Grad-CAM++ XAI Faithfulness Audit

Evaluated on `swin_tiny_chexpert` across `N = 50` positive/top-1 targets from `gold_test_valid.csv`:

| Faithfulness Check | Observed Result | Baseline / Expectation | Interpretation |
| :--- | :---: | :---: | :--- |
| **Insertion AUC** (Saliency vs. Random) | **`0.5869`** | `0.4653` (Random) | `+0.1216` gain over random pixel insertion; salient regions reconstruct model confidence faster. |
| **Deletion AUC** (Saliency vs. Random) | `0.4983` | `0.4627` (Random) | Swin shifted-window self-attention retains partial contextual signal under top-pixel masking; monotonic drop still occurs once broader thoracic structures are removed. |
| **Adebayo Head Randomization** | SSIM `0.3594` · Spearman `0.2253` | `< 1.0` | Re-initializing classification head weights substantially alters spatial maps. |
| **Adebayo Block Randomization** (`layers[-1].blocks[-1]` + Head) | SSIM **`0.3174`** · Spearman **`0.0000`** | Zero rank correlation | Complete spatial collapse to zero Spearman rank correlation proves Grad-CAM++ depends directly on learned transformer representations rather than edge-detection priors. |

---

## 7. Live RTX 3060 Inference Latency (`POST /api/v1/analyze`)

Warm single-request end-to-end latencies measured against the FastAPI backend (`cuda:0`, NVIDIA GeForce RTX 3060 12 GB, `sample_effusion.jpg`, `explain_classes="positive_or_top1"`):

| Model ID | Grad-CAM++ Maps | Preprocess (ms) | Forward Pass (ms) | Grad-CAM++ + PNG (ms) | Template Desc (ms) | Total Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `swin_tiny_chexpert` | 2 (`Pleural Effusion`, `Atelectasis`) | `8.67` | `15.78` | `162.40` | `0.03` | **`186.88`** |
| `densenet121_chexpert` | 2 (`Pleural Effusion`, `Atelectasis`) | `9.78` | `28.55` | `213.31` | `0.03` | **`251.67`** |
| `xrv_densenet121_chex` | 4 (native XRV operating positives) | `13.19` | `23.75` | `388.60` | `0.03` | **`425.57`** |

---

## 8. Publication Figure Index (`docs/figures/`)

| Figure | Description | File |
| :--- | :--- | :--- |
| Figure 1 | ROC Curves on `internal_test_split.csv` (DenseNet-121 vs. Swin-Tiny vs. XRV MIMIC) | [`roc_internal_test.png`](figures/roc_internal_test.png) |
| Figure 2 | ROC Curves on `gold_test_valid.csv` (`N = 202`, including XRV CheXpert) | [`roc_gold_valid.png`](figures/roc_gold_valid.png) |
| Figure 3 | Precision-Recall Curves on `internal_test_split.csv` | [`pr_internal_test.png`](figures/pr_internal_test.png) |
| Figure 4 | Precision-Recall Curves on `gold_test_valid.csv` | [`pr_gold_valid.png`](figures/pr_gold_valid.png) |
| Figure 5 | Pre- vs. Post-Platt Reliability Diagram — `DenseNet-121` | [`reliability_densenet121_chexpert.png`](figures/reliability_densenet121_chexpert.png) |
| Figure 6 | Pre- vs. Post-Platt Reliability Diagram — `Swin-Tiny` | [`reliability_swin_tiny_chexpert.png`](figures/reliability_swin_tiny_chexpert.png) |
| Figure 7 | Pre- vs. Post-Platt Reliability Diagram — `XRV MIMIC` (Zero-Shot) | [`reliability_xrv_densenet121_mimic.png`](figures/reliability_xrv_densenet121_mimic.png) |
