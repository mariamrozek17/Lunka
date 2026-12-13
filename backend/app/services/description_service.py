"""Deterministic XAI-grounded clinical template description generator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from backend.app.core.constants import LIMITATIONS_NOTICE
from backend.app.core.errors import APIError


def _format_natural_list(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


class BaseDescriptionGenerator(ABC):
    """Strategy interface for automated radiographic description generation."""

    mode: str

    @abstractmethod
    def generate(
        self,
        *,
        model_display_name: str,
        model_family: str,
        predictions: list[dict[str, Any]],
        heatmaps: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Generate structured summary, findings, impression, and limitations notice."""


class DeterministicTemplateGenerator(BaseDescriptionGenerator):
    """Offline, zero-hallucination clinical template grounded in probabilities and XAI zones."""

    mode: str = "template"

    def generate(
        self,
        *,
        model_display_name: str,
        model_family: str,
        predictions: list[dict[str, Any]],
        heatmaps: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        positives = [p for p in predictions if p["is_positive"]]
        borderline = [
            p for p in predictions if not p["is_positive"] and p["confidence_tier"] == "BORDERLINE"
        ]
        low = [p for p in predictions if not p["is_positive"] and p["confidence_tier"] == "LOW"]

        # 1. Summary
        if positives:
            pos_names = _format_natural_list([p["pathology"] for p in positives])
            summary = (
                f"Automated research analysis ({model_display_name}) identified "
                f"{len(positives)} target finding(s) exceeding calibrated operating thresholds: "
                f"{pos_names}."
            )
        else:
            summary = (
                f"Automated research analysis ({model_display_name}) did not identify any of "
                f"the 5 target findings above calibrated operating thresholds."
            )

        # 2. Findings
        findings: list[str] = []
        for pred in positives + borderline:
            name = pred["pathology"]
            prob_pct = pred["calibrated_probability"] * 100.0
            thr_pct = pred["threshold"] * 100.0
            tier = pred["confidence_tier"]

            if tier == "HIGH":
                lead = (
                    f"{name}: High calibrated confidence "
                    f"({prob_pct:.1f}%, threshold {thr_pct:.1f}%)"
                )
            elif tier == "MODERATE":
                lead = (
                    f"{name}: Moderate calibrated confidence "
                    f"({prob_pct:.1f}%, threshold {thr_pct:.1f}%)"
                )
            else:
                lead = (
                    f"{name}: Borderline signal ({prob_pct:.1f}%, below threshold {thr_pct:.1f}%)"
                )

            hm = heatmaps.get(name)
            zones = hm.get("spatial_zones", []) if hm else []
            if zones:
                zone_text = _format_natural_list(zones)
                findings.append(f"{lead}; Grad-CAM++ attention concentrated in the {zone_text}.")
            elif tier == "BORDERLINE":
                findings.append(
                    f"{lead}; warrants visual correlation without exceeding operating point."
                )
            else:
                findings.append(f"{lead}.")

        if low:
            low_items = [
                f"{p['pathology']} ({p['calibrated_probability'] * 100.0:.1f}%)" for p in low
            ]
            findings.append(
                f"{_format_natural_list(low_items)}: Low calibrated confidence below "
                "operating thresholds."
            )

        # 3. Impression
        if positives:
            impression_parts: list[str] = []
            for pred in positives:
                name = pred["pathology"]
                hm = heatmaps.get(name)
                zones = hm.get("spatial_zones", []) if hm else []
                if zones:
                    impression_parts.append(f"{name} ({_format_natural_list(zones)})")
                else:
                    impression_parts.append(name)
            impression = (
                "Findings exceeding operating thresholds: "
                + _format_natural_list(impression_parts)
                + " within the 5-pathology research scope."
            )
        else:
            impression = (
                "No target pathologies exceeded calibrated operating thresholds within the "
                "5-pathology research scope."
            )

        return {
            "generator_mode": self.mode,
            "summary": summary,
            "findings": findings,
            "impression": impression,
            "limitations_notice": LIMITATIONS_NOTICE,
        }


def get_description_generator(mode: str) -> BaseDescriptionGenerator:
    """Return the active description generator for MVP ('template' only)."""
    if mode == "template":
        return DeterministicTemplateGenerator()
    if mode == "hybrid_llm":
        raise APIError(
            status_code=422,
            code="INVALID_PARAMETER",
            message=(
                "description_mode='hybrid_llm' is a post-MVP stretch feature deferred until "
                "after Phase 5. Use description_mode='template'."
            ),
            details={"supported_description_modes": ["template"]},
        )
    raise APIError(
        status_code=422,
        code="INVALID_PARAMETER",
        message=f"Unsupported description_mode '{mode}'.",
        details={"supported_description_modes": ["template"]},
    )
