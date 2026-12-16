# Demo Chest Radiographs

Six de-identified frontal chest radiographs (`320px` short-side JPEGs) selected from held-out CheXpert test partitions (`gold_test_valid.csv` and `internal_test_split.csv`, with zero overlap against training or validation patients). Each file passes input validation with zero out-of-distribution warnings and is intended for local testing and thesis demonstrations.

| File | Source Split | Ground Truth (5 CheXpert Classes) | Swin-Tiny Expected Positives (Calibrated) | DenseNet-121 Expected Positives (Calibrated) |
| :--- | :--- | :--- | :--- | :--- |
| `01_pleural_effusion.jpg` | `internal_test` | `Pleural Effusion` | `Pleural Effusion` (`74.0%`, `Right Lower Zone`) | `Pleural Effusion` (`75.8%`, `Right Lower Zone`) |
| `02_cardiomegaly_edema.jpg` | `internal_test` | `Cardiomegaly`, `Edema` | `Edema` (`89.5%`), `Cardiomegaly` (`80.9%`, `Central / Cardiomediastinal`) | `Edema` (`92.2%`), `Cardiomegaly` (`73.2%`, `Central / Cardiomediastinal`) |
| `03_consolidation_atelectasis.jpg` | `internal_test` | `Atelectasis`, `Consolidation` | `Atelectasis` (`49.0%`), `Consolidation` (`8.9%`) | `Atelectasis` (`38.8%`), `Consolidation` (`11.5%`) |
| `04_multi_pathology.jpg` | `gold_test_valid` | `Atelectasis`, `Cardiomegaly`, `Edema`, `Pleural Effusion` | `Pleural Effusion` (`83.9%`), `Edema` (`72.9%`), `Cardiomegaly` (`39.8%`), `Atelectasis` (`25.8%`), `Consolidation` (`10.6%`) | `Pleural Effusion` (`88.7%`), `Edema` (`71.3%`), `Cardiomegaly` (`55.3%`), `Atelectasis` (`28.5%`), `Consolidation` (`12.3%`) |
| `05_normal_baseline.jpg` | `gold_test_valid` | `No Finding` (all 5 negative) | None (max `1.6%`) | None (max `0.9%`) |
| `06_model_contrast.jpg` | `gold_test_valid` | `Atelectasis`, `Consolidation`, `Edema`, `Pleural Effusion` | `Pleural Effusion` (`81.8%`), `Edema` (`60.7%`), `Atelectasis` (`35.6%`), `Consolidation` (`8.9%`) | `Pleural Effusion` (`80.5%`), `Atelectasis` (`39.7%`), `Consolidation` (`13.6%`); `Edema` below threshold (`20.1%` vs `24.3%`) |

Use `06_model_contrast.jpg` to compare ViT (`Swin-Tiny`) and CNN (`DenseNet-121`) behavior on bilateral `Edema` (`60.7%` vs `20.1%`).

> Stanford AIMI DUA Notice: CheXpert images are subject to the Stanford AIMI Research Use Agreement. These six de-identified thumbnails are included strictly for local demonstration and academic evaluation.
