---
name: gradcam-xai
description: >-
  Use this skill when implementing, debugging, or auditing Grad-CAM++ visual
  explainability, target layer hooks, Swin BHWC reshape transforms, RGBA heatmap
  PNG generation, radiological 6-zone extraction, or Insertion/Deletion XAI checks.
---

# Grad-CAM++ Explainability Runbook

Follow [PROJECT_DOCUMENTATION.md](../../../docs/PROJECT_DOCUMENTATION.md) Section 4.1 and Section 4.2 (Zone Extraction).

## Core Configuration

- **Library & Method:** `grad-cam~1.5.7` using `pytorch_grad_cam.GradCAMPlusPlus` (handles bilateral and multi-focal thoracic findings better than vanilla Grad-CAM).
- **Raw Logit Targets:** Always run backward passes on **raw pre-sigmoid logits** with `ClassifierOutputTarget(class_idx)`. For `TorchXRayVision`, ensure `model.op_threshs = None` and `model.apply_sigmoid = False` so gradients never saturate or hit `op_norm`.
- **Concurrency Safety:** Backward hooks mutate model state; never share an unlocked model instance across threads/async tasks (backend wraps inference + Grad-CAM++ in per-model `asyncio.Lock` + `run_in_threadpool`).

## Exact Target Layers & Framework Pitfalls

1. **`DenseNet-121` (`timm` & `torchxrayvision`):**
   - Target layer: `[model.features.denseblock4.denselayer16]` (`[B, 1024, 7, 7]`).
   - **CRITICAL PITFALL:** Never hook `model.features.norm5` directly — `DenseNet.forward()` executes `F.relu(out, inplace=True)` immediately afterward, causing a PyTorch backward-hook `RuntimeError`.
2. **`Swin-Tiny` (`timm >= 1.0`, `swin_tiny_patch4_window7_224.ms_in22k_ft_in1k`):**
   - Target layer: `[model.layers[-1].blocks[-1].norm1]`.
   - **CRITICAL PITFALL:** `timm >= 1.0` Swin blocks output **4D `BHWC`** (`[B, 7, 7, 768]`), whereas older code expects 3D `BLC` (`[B, 49, 768]`). Always use this defensive `reshape_transform`:

```python
def swin_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2).contiguous()
    if tensor.ndim == 3:
        b, n, c = tensor.shape
        side = int(n ** 0.5)
        if side * side != n:
            raise ValueError(f"Expected square token grid, got {n}")
        return tensor.reshape(b, side, side, c).permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Unsupported Swin activation ndim={tensor.ndim}")
```

## Transparent RGBA PNG & Radiological Zone Extraction

1. **Heatmap Post-Processing:**
   - Normalize CAM to `[0.0, 1.0]` (`cam / (cam.max() + 1e-8)`), upsample bicubic to **`512x512`**, clip `[0, 1]`.
   - Apply colormap (`inferno` default; `turbo` or `jet` supported).
   - Encode as **transparent RGBA PNG**: set `alpha = 0` for normalized values `< 0.15` (noise floor), and scale `[0.15, 1.0]` linearly to `alpha = [0, 235]` so the frontend blends opacity at 60 FPS with zero backend round-trips.
2. **6+1 Radiological Zone Grid (Viewer-Left = Patient Anatomical Right):**
   - Horizontal bands: `Right` (`0–40%` width), `Central / Cardiomediastinal` (`35–65%`), `Left` (`60–100%`).
   - Vertical bands: `Upper` (`0–33%` height), `Mid` (`33–67%`), `Lower` (`67–100%`).
   - Report zones with mean activation `> 0.45` (or top-2 peak zones) plus normalized `(x, y)` peak coordinates in `[0.0, 1.0]`.

## Quantitative Thesis Audits & Verification

- Run `uv run pytest tests/ml/test_gradcam_shapes.py -q` verifying non-NaN `[0.0, 1.0]` heatmaps for `DenseNet-121`, `Swin-Tiny` (both 4D `BHWC` and 3D `BLC`), and `TorchXRayVision` (`op_threshs=None`).
- For Phase 2 audit (`ml/scripts/run_xai_audit.py` on `gold_test_valid.csv`): verify **Insertion AUC > random**, **Deletion AUC < random**, and **Adebayo et al. parameter-randomization** causes sharp `SSIM` degradation.
