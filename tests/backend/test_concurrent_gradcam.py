"""Concurrency stress tests (per-model lock serialization) and live RTX 3060 smoke test."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import httpx
import pandas as pd
import pytest
import torch

from backend.app.core.config import REPO_ROOT, Settings
from backend.app.main import create_app
from backend.app.schemas.analyze import AnalyzeResponse
from ml.src.datasets.chexpert_dataset import resolve_chexpert_image_path
from ml.src.models.registry_specs import TARGET_PATHOLOGIES
from tests.backend.conftest import make_cxr_like_png

_DN_CKPT = REPO_ROOT / "ml" / "artifacts" / "checkpoints" / "densenet121_chexpert" / "best.pt"
_SWIN_CKPT = REPO_ROOT / "ml" / "artifacts" / "checkpoints" / "swin_tiny_chexpert" / "best.pt"
_CAL_JSON = REPO_ROOT / "ml" / "artifacts" / "calibration_and_thresholds.json"
_LIVE_READY = (
    torch.cuda.is_available()
    and _DN_CKPT.exists()
    and _SWIN_CKPT.exists()
    and _CAL_JSON.exists()
)


async def test_concurrent_gradcam_swin_serialization(build_mock_app) -> None:
    app = build_mock_app()
    png_bytes = make_cxr_like_png()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            tasks = [
                ac.post(
                    "/api/v1/analyze",
                    files={"file": (f"cxr_{i}.png", png_bytes, "image/png")},
                    data={"model_id": "swin_tiny_chexpert", "explain_classes": "all"},
                )
                for i in range(5)
            ]
            responses = await asyncio.gather(*tasks)

        assert all(r.status_code == 200 for r in responses)
        parsed = [AnalyzeResponse.model_validate(r.json()) for r in responses]

        # Deterministic CPU model + lock serialization must produce identical outputs.
        ref_preds = parsed[0].predictions
        ref_heatmaps = parsed[0].explainability.heatmaps
        for item in parsed[1:]:
            assert item.predictions == ref_preds
            for p_name in TARGET_PATHOLOGIES:
                assert (
                    item.explainability.heatmaps[p_name].heatmap_rgba_base64
                    == ref_heatmaps[p_name].heatmap_rgba_base64
                )

        assert app.state.registry.entries["swin_tiny_chexpert"].max_concurrency_observed == 1


async def test_concurrent_mixed_models_serialization(build_mock_app) -> None:
    app = build_mock_app()
    png_bytes = make_cxr_like_png()
    model_sequence = [
        "swin_tiny_chexpert",
        "swin_tiny_chexpert",
        "densenet121_chexpert",
        "densenet121_chexpert",
        "xrv_densenet121_chex",
    ]

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            tasks = [
                ac.post(
                    "/api/v1/analyze",
                    files={"file": (f"cxr_{i}.png", png_bytes, "image/png")},
                    data={"model_id": mid, "explain_classes": "positive_or_top1"},
                )
                for i, mid in enumerate(model_sequence)
            ]
            responses = await asyncio.gather(*tasks)

        assert all(r.status_code == 200 for r in responses)
        for mid in ("swin_tiny_chexpert", "densenet121_chexpert", "xrv_densenet121_chex"):
            assert app.state.registry.entries[mid].max_concurrency_observed == 1


def _load_real_or_synthetic_cxr() -> tuple[str, bytes, str]:
    gold_csv = REPO_ROOT / "ml" / "data" / "splits" / "gold_test_valid.csv"
    raw_root = REPO_ROOT / "ml" / "data" / "raw" / "CheXpert-v1.0-small"
    if gold_csv.exists():
        df = pd.read_csv(gold_csv)
        if not df.empty:
            img_path = resolve_chexpert_image_path(raw_root, str(df.iloc[0]["Path"]))
            if img_path.exists():
                return img_path.name, Path(img_path).read_bytes(), "image/jpeg"
    return "synthetic_cxr.png", make_cxr_like_png(), "image/png"


@pytest.mark.skipif(not _LIVE_READY, reason="Requires CUDA GPU, trained checkpoints, and cal JSON.")
async def test_live_rtx_3060_checkpoints_and_latency() -> None:
    app = create_app(settings=Settings(device="cuda", model_load_strategy="preload"))
    filename, img_bytes, mime = _load_real_or_synthetic_cxr()
    cal_data = json.loads(_CAL_JSON.read_text(encoding="utf-8"))["models"]
    xrv_expected_threshs = cal_data["xrv_densenet121_chex"]["native_op_threshs"]

    async with app.router.lifespan_context(app):
        assert app.state.registry.device.type == "cuda"
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            for mid in ("densenet121_chexpert", "swin_tiny_chexpert", "xrv_densenet121_chex"):
                # Warm-up request (initializes cuDNN/GPU kernels)
                warmup = await ac.post(
                    "/api/v1/analyze",
                    files={"file": (filename, img_bytes, mime)},
                    data={"model_id": mid, "explain_classes": "positive_or_top1"},
                )
                assert warmup.status_code == 200

                # Timed warm request
                resp = await ac.post(
                    "/api/v1/analyze",
                    files={"file": (filename, img_bytes, mime)},
                    data={"model_id": mid, "explain_classes": "positive_or_top1"},
                )
                assert resp.status_code == 200
                parsed = AnalyzeResponse.model_validate(resp.json())
                assert len(parsed.explainability.heatmaps) >= 1
                assert parsed.inference_metadata.device == "cuda:0"
                assert parsed.inference_metadata.total_latency_ms < 500.0, (
                    f"{mid} warm latency {parsed.inference_metadata.total_latency_ms}ms >= 500ms"
                )

                if mid == "xrv_densenet121_chex":
                    for pred in parsed.predictions:
                        assert pred.threshold == pytest.approx(
                            float(xrv_expected_threshs[pred.pathology]), abs=1e-4
                        )

            # 5 concurrent live requests on swin_tiny_chexpert
            concurrent_tasks = [
                ac.post(
                    "/api/v1/analyze",
                    files={"file": (filename, img_bytes, mime)},
                    data={"model_id": "swin_tiny_chexpert", "explain_classes": "positive_or_top1"},
                )
                for _ in range(5)
            ]
            concurrent_resps = await asyncio.gather(*concurrent_tasks)
            assert all(r.status_code == 200 for r in concurrent_resps)
            assert app.state.registry.entries["swin_tiny_chexpert"].max_concurrency_observed == 1


async def test_cancelled_run_locked_keeps_lock_until_worker_finishes(build_mock_app) -> None:
    app = build_mock_app()
    async with app.router.lifespan_context(app):
        registry = app.state.registry
        entry = registry.entries["swin_tiny_chexpert"]
        worker_started = threading.Event()
        release_worker = threading.Event()

        def _slow_task(e):
            with e.track_concurrency():
                worker_started.set()
                release_worker.wait(timeout=2.0)
            return "ok"

        task = asyncio.create_task(registry.run_locked(entry, _slow_task, timeout=10.0))
        while not worker_started.is_set():
            await asyncio.sleep(0.01)

        # Cancel caller mid-flight; lock must remain held while worker thread is active.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert entry.lock.locked() is True

        release_worker.set()
        for _ in range(100):
            if not entry.lock.locked():
                break
            await asyncio.sleep(0.01)
        assert entry.lock.locked() is False
        assert entry.max_concurrency_observed == 1
