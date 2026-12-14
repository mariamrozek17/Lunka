"""Application settings backed by environment variables and .env defaults."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT: Path = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Runtime settings for the Lunka inference and explainability API."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    device: str = "auto"
    model_load_strategy: Literal["preload", "lazy"] = "preload"
    inference_timeout_seconds: float = 30.0

    checkpoints_dir: str = "ml/artifacts/checkpoints"
    calibration_file: str = "ml/artifacts/calibration_and_thresholds.json"
    benchmark_file: str = "ml/artifacts/benchmark_results.json"

    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    max_upload_mb: int = 15
    executor_max_workers: int = 2

    served_model_ids: tuple[str, ...] = (
        "densenet121_chexpert",
        "swin_tiny_chexpert",
        "xrv_densenet121_chex",
    )
    default_model_id: str = "swin_tiny_chexpert"

    def resolve_path(self, raw_path: str | Path) -> Path:
        """Resolve a path relative to REPO_ROOT if not already absolute."""
        p = Path(raw_path)
        return p if p.is_absolute() else (REPO_ROOT / p)

    @property
    def checkpoints_path(self) -> Path:
        return self.resolve_path(self.checkpoints_dir)

    @property
    def calibration_path(self) -> Path:
        return self.resolve_path(self.calibration_file)

    @property
    def benchmark_path(self) -> Path:
        return self.resolve_path(self.benchmark_file)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb) * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
