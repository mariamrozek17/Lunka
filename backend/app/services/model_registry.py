"""Singleton model registry, artifact loading, and per-model thread-safe locking."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from backend.app.core.config import Settings
from backend.app.core.errors import APIError
from ml.src.models.factory import XRVLogitAdapter, build_model
from ml.src.models.registry_specs import TARGET_PATHOLOGIES, ModelSpec, get_model_spec
from ml.src.utils.reproducibility import get_hardware_summary, resolve_device
from ml.src.xai.gradcam import GradCAMPlusPlusExplainer

logger = logging.getLogger("lunka.registry")


@dataclass
class ModelEntry:
    """Registered model wrapper carrying its explainer, calibration, and concurrency lock."""

    model_id: str
    spec: ModelSpec
    model: nn.Module | None
    explainer: GradCAMPlusPlusExplainer | None
    calibration: dict[str, Any]
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    checkpoint_path: Path | None = None
    load_error: str | None = None
    _loader: Callable[[], tuple[nn.Module, GradCAMPlusPlusExplainer, dict[str, Any]]] | None = None

    # Thread-safe concurrency probe for verifying mutual exclusion in worker threads.
    _active_count: int = field(default=0, init=False, repr=False)
    max_concurrency_observed: int = field(default=0, init=False)
    _probe_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.explainer is not None

    @contextmanager
    def track_concurrency(self) -> Iterator[None]:
        """Track simultaneous execution inside worker threads to verify lock serialization."""
        with self._probe_lock:
            self._active_count += 1
            if self._active_count > self.max_concurrency_observed:
                self.max_concurrency_observed = self._active_count
        try:
            yield
        finally:
            with self._probe_lock:
                self._active_count -= 1


def _build_default_xrv_calibration(model: nn.Module) -> dict[str, Any]:
    if isinstance(model, XRVLogitAdapter):
        thresh_tensor = model.native_op_threshs.detach().cpu().tolist()
        native_threshs = {
            p: float(thresh_tensor[idx]) for idx, p in enumerate(TARGET_PATHOLOGIES)
        }
    else:
        native_threshs = {p: 0.5 for p in TARGET_PATHOLOGIES}
    return {
        "calibration_method": "none_raw_sigmoid",
        "threshold_strategy": "xrv_native_op_threshs",
        "platt_params": None,
        "native_op_threshs": native_threshs,
    }


class ModelRegistry:
    """Manages loaded ML models, calibration metadata, and bounded thread-pool execution."""

    def __init__(
        self,
        *,
        device: torch.device,
        entries: dict[str, ModelEntry],
        benchmark: dict[str, Any],
        max_workers: int = 2,
    ) -> None:
        self.device = device
        self.entries = entries
        self.benchmark = benchmark
        self.started_at = time.monotonic()
        # Use a dedicated bounded ThreadPoolExecutor instead of Starlette's unbounded
        # run_in_threadpool so concurrent Grad-CAM workloads respect max_workers=2.
        self.executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="lunka-infer",
        )
        self._hw_summary = get_hardware_summary()

    @classmethod
    def from_artifacts(cls, settings: Settings) -> ModelRegistry:
        """Load registered models and calibration/benchmark JSON artifacts from disk."""
        device = resolve_device(settings.device)

        cal_models: dict[str, Any] = {}
        if settings.calibration_path.exists():
            cal_raw = json.loads(settings.calibration_path.read_text(encoding="utf-8"))
            cal_models = cal_raw.get("models", {})
        else:
            logger.error("Calibration file not found at %s", settings.calibration_path)

        benchmark: dict[str, Any] = {}
        if settings.benchmark_path.exists():
            benchmark = json.loads(settings.benchmark_path.read_text(encoding="utf-8"))

        entries: dict[str, ModelEntry] = {}
        for model_id in settings.served_model_ids:
            spec = get_model_spec(model_id)
            cal_entry = cal_models.get(model_id, {})
            ckpt_path = (
                None if spec.is_reference else settings.checkpoints_path / model_id / "best.pt"
            )

            def _make_loader(
                m_id: str = model_id,
                m_spec: ModelSpec = spec,
                m_ckpt: Path | None = ckpt_path,
                m_cal: dict[str, Any] = cal_entry,
            ) -> Callable[[], tuple[nn.Module, GradCAMPlusPlusExplainer, dict[str, Any]]]:
                def _load() -> tuple[nn.Module, GradCAMPlusPlusExplainer, dict[str, Any]]:
                    if m_spec.is_reference:
                        model = build_model(m_id, pretrained=True)
                        effective_cal = (
                            m_cal
                            if m_cal.get("calibration_method") == "none_raw_sigmoid"
                            else _build_default_xrv_calibration(model)
                        )
                    else:
                        if m_ckpt is None or not m_ckpt.exists():
                            raise FileNotFoundError(f"Missing checkpoint at {m_ckpt}")
                        if not m_cal or "platt_params" not in m_cal:
                            raise ValueError(
                                f"Missing Platt calibration entry for '{m_id}' in calibration JSON."
                            )
                        model = build_model(m_id, pretrained=False, checkpoint_path=m_ckpt)
                        effective_cal = m_cal

                    model = model.to(device).eval()
                    explainer = GradCAMPlusPlusExplainer(model, m_id)
                    return model, explainer, effective_cal

                return _load

            loader_fn = _make_loader()
            if settings.model_load_strategy == "preload":
                try:
                    model, explainer, effective_cal = loader_fn()
                    entries[model_id] = ModelEntry(
                        model_id=model_id,
                        spec=spec,
                        model=model,
                        explainer=explainer,
                        calibration=effective_cal,
                        checkpoint_path=ckpt_path,
                        _loader=loader_fn,
                    )
                    logger.info("Preloaded model '%s' on %s", model_id, device)
                except Exception as exc:
                    logger.exception("Failed to preload model '%s'", model_id, exc_info=exc)
                    entries[model_id] = ModelEntry(
                        model_id=model_id,
                        spec=spec,
                        model=None,
                        explainer=None,
                        calibration=cal_entry,
                        checkpoint_path=ckpt_path,
                        load_error=str(exc),
                        _loader=None,
                    )
            else:
                entries[model_id] = ModelEntry(
                    model_id=model_id,
                    spec=spec,
                    model=None,
                    explainer=None,
                    calibration=cal_entry,
                    checkpoint_path=ckpt_path,
                    _loader=loader_fn,
                )

        return cls(
            device=device,
            entries=entries,
            benchmark=benchmark,
            max_workers=settings.executor_max_workers,
        )

    @classmethod
    def from_models(
        cls,
        models: dict[str, tuple[nn.Module, dict[str, Any]]],
        *,
        device: str = "cpu",
        benchmark: dict[str, Any] | None = None,
        max_workers: int = 2,
    ) -> ModelRegistry:
        """Construct a ModelRegistry from pre-built model instances (for unit/integration tests)."""
        torch_device = resolve_device(device)
        entries: dict[str, ModelEntry] = {}
        for model_id, (model, calibration) in models.items():
            spec = get_model_spec(model_id)
            prepared = model.to(torch_device).eval()
            explainer = GradCAMPlusPlusExplainer(prepared, model_id)
            entries[model_id] = ModelEntry(
                model_id=model_id,
                spec=spec,
                model=prepared,
                explainer=explainer,
                calibration=calibration,
            )
        return cls(
            device=torch_device,
            entries=entries,
            benchmark=benchmark or {},
            max_workers=max_workers,
        )

    def get_entry(self, model_id: str) -> ModelEntry:
        """Return a registered ModelEntry or raise APIError 422/503."""
        if model_id not in self.entries:
            raise APIError(
                status_code=422,
                code="UNKNOWN_MODEL_ID",
                message=f"Model '{model_id}' is not registered.",
                details={"valid_model_ids": list(self.entries.keys())},
            )
        entry = self.entries[model_id]
        if not entry.is_loaded and entry._loader is None:
            raise APIError(
                status_code=503,
                code="MODEL_NOT_LOADED",
                message=f"Model '{model_id}' failed to load and is currently unavailable.",
                details={"reason": entry.load_error},
            )
        return entry

    async def run_locked(
        self,
        entry: ModelEntry,
        fn: Callable[..., Any],
        *args: Any,
        timeout: float,
        **kwargs: Any,
    ) -> Any:
        """Execute blocking model inference/Grad-CAM++ under the model's asyncio.Lock.

        On timeout, lock ownership transfers to a done-callback on the underlying future
        so the lock is never released while PyTorch backward hooks are still active.
        """
        await entry.lock.acquire()
        released_by_timeout = False
        try:
            loop = asyncio.get_running_loop()

            def _execute() -> Any:
                if not entry.is_loaded:
                    if entry._loader is None:
                        raise APIError(
                            status_code=503,
                            code="MODEL_NOT_LOADED",
                            message=f"Model '{entry.model_id}' is unavailable.",
                        )
                    model, explainer, effective_cal = entry._loader()
                    entry.model = model
                    entry.explainer = explainer
                    entry.calibration = effective_cal
                return fn(entry, *args, **kwargs)

            fut = loop.run_in_executor(self.executor, partial(_execute))
            try:
                return await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)
            except TimeoutError as exc:
                if not fut.done():
                    released_by_timeout = True
                    fut.add_done_callback(lambda _f: entry.lock.release())
                raise APIError(
                    status_code=504,
                    code="INFERENCE_TIMEOUT",
                    message=f"Inference exceeded the {timeout:.0f}s processing timeout.",
                    details={"model_id": entry.model_id, "timeout_seconds": timeout},
                ) from exc
            except BaseException:
                # Client disconnects or task cancellation must not release entry.lock
                # while PyTorch backward hooks are still active in the worker thread.
                if not fut.done():
                    released_by_timeout = True
                    fut.add_done_callback(lambda _f: entry.lock.release())
                raise
        finally:
            if not released_by_timeout:
                entry.lock.release()

    def health_info(self, service_version: str) -> dict[str, Any]:
        """Return liveness/readiness telemetry for GET /api/v1/health."""
        loaded = [mid for mid, entry in self.entries.items() if entry.is_loaded]
        device_str = "cuda:0" if self.device.type == "cuda" else "cpu"
        gpu_name = self._hw_summary.get("gpu_name") if self.device.type == "cuda" else None
        status = "healthy" if loaded else "degraded"
        return {
            "status": status,
            "service_version": service_version,
            "device": device_str,
            "gpu_name": gpu_name,
            "loaded_models": loaded,
            "uptime_seconds": round(time.monotonic() - self.started_at, 2),
        }

    def model_infos(self) -> list[dict[str, Any]]:
        """Return formatted ModelInfo dictionaries for GET /api/v1/models."""
        gold_models = self.benchmark.get("gold_test_valid", {}).get("models", {})
        internal_models = self.benchmark.get("internal_test", {}).get("models", {})

        items: list[dict[str, Any]] = []
        for model_id, entry in self.entries.items():
            spec = entry.spec
            arch = (
                f"torchxrayvision:{spec.backbone_name}"
                if spec.source == "torchxrayvision"
                else spec.backbone_name
            )
            gold_auroc = gold_models.get(model_id, {}).get("macro_auroc")
            internal_auroc = internal_models.get(model_id, {}).get("macro_auroc")
            items.append(
                {
                    "model_id": model_id,
                    "display_name": spec.display_name,
                    "family": spec.family,
                    "architecture": arch,
                    "input_size": list(spec.input_size),
                    "is_reference": spec.is_reference,
                    "is_loaded": entry.is_loaded,
                    "target_pathologies": list(TARGET_PATHOLOGIES),
                    "benchmark_metrics": {
                        "gold_test_macro_auroc": (
                            round(float(gold_auroc), 4) if gold_auroc is not None else None
                        ),
                        "internal_test_macro_auroc": (
                            round(float(internal_auroc), 4)
                            if internal_auroc is not None
                            else None
                        ),
                    },
                    "calibration_method": entry.calibration.get(
                        "calibration_method", spec.calibration_method
                    ),
                    "threshold_strategy": entry.calibration.get(
                        "threshold_strategy", spec.threshold_strategy
                    ),
                }
            )
        return items

    def shutdown(self) -> None:
        """Cleanly terminate the bounded inference thread pool."""
        self.executor.shutdown(wait=True, cancel_futures=True)
