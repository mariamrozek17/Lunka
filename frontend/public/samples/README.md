# Bundled Sample Chest Radiographs (Local Thesis Demo)

These three de-identified frontal chest radiographs (`~50 KB` downsampled `320px` JPEGs) are sourced from the held-out radiologist-consensus validation split (`gold_test_valid.csv`) of `CheXpert-v1.0-small`:

| Preset File | Source Study | Radiologist Consensus Ground Truth (5 Target Classes) |
| :--- | :--- | :--- |
| `sample_effusion.jpg` | `valid/patient64577/study1/view1_frontal.jpg` | `Pleural Effusion` (`1`) |
| `sample_cardiomegaly_edema.jpg` | `valid/patient64596/study1/view1_frontal.jpg` | `Cardiomegaly` (`1`), `Edema` (`1`), `Pleural Effusion` (`1`) |
| `sample_normal.jpg` | `valid/patient64544/study1/view1_frontal.jpg` | `No Finding` (all 5 target pathologies `0`) |

> **Data Use Agreement (DUA) Note for Public Repositories:** `CheXpert-v1.0-small` is governed by the Stanford AIMI Research Use Agreement, which prohibits public redistribution of dataset images. These three validation thumbnails are bundled strictly for **local/private thesis defense demonstrations and local Playwright E2E testing**. Before making this repository public on GitHub, add `frontend/public/samples/*.jpg` to `.gitignore` and replace them with public-domain / CC0 radiographs (e.g., NIH ChestX-ray14 or Open-i Indiana University CXR).
