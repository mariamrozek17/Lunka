"use client";

import { cn } from "@/lib/utils";
import type { Prediction } from "@/types/analysis";

interface FindingsMatrixProps {
  predictions: Prediction[];
  calibrationMethod: string;
  thresholdStrategy: string;
  selectedPathology: string;
  onSelectPathology: (pathology: string) => void;
  isUpgradingAll?: boolean;
}

export function FindingsMatrix({
  predictions,
  calibrationMethod,
  thresholdStrategy,
  selectedPathology,
  onSelectPathology,
  isUpgradingAll = false,
}: FindingsMatrixProps) {
  const isPlatt = calibrationMethod === "platt_scaling";
  const calLabel = isPlatt ? "PLATT" : "RAW SIGMOID";
  const thrLabel = thresholdStrategy === "youden_j" ? "YOUDEN J" : "XRV THR";

  return (
    <section
      aria-label="Multi-Label Findings Matrix"
      data-testid="confidence-chart-panel"
      className="border-b border-[#222225]"
    >
      <div className="flex items-center justify-between gap-2 border-b border-[#222225] bg-[#111113]/50 px-4 py-2">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[#A1A1AA]">
          Findings Matrix · 5 Targets
        </span>
        <span
          data-testid="calibration-method-badge"
          className="font-mono text-[10px] uppercase tracking-[0.08em] text-[#71717A]"
        >
          {calLabel} · {thrLabel}
        </span>
      </div>

      <div className="divide-y divide-[#222225]">
        {predictions.map((pred, idx) => {
          const probPct = Math.min(100, Math.max(0, pred.calibrated_probability * 100));
          const thrPct = Math.min(100, Math.max(0, pred.threshold * 100));
          const isSelected = pred.pathology === selectedPathology;
          const isHighPos = pred.is_positive && pred.confidence_tier === "HIGH";
          const isBorderline = !pred.is_positive && pred.confidence_tier === "BORDERLINE";

          return (
            <button
              key={pred.pathology}
              type="button"
              aria-pressed={isSelected}
              data-testid={`finding-row-${pred.pathology}`}
              onClick={() => onSelectPathology(pred.pathology)}
              className={cn(
                "block w-full border-l-2 px-4 py-2.5 text-left transition",
                isSelected
                  ? pred.is_positive
                    ? "border-l-[#F59E0B] bg-[#111113]"
                    : "border-l-[#F4F4F5] bg-[#111113]"
                  : "border-l-transparent bg-[#09090B] hover:bg-[#111113]/70",
              )}
            >
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <span className="font-mono tabular-nums text-[10px] text-[#71717A]">
                    [{idx + 1}]
                  </span>
                  <span className="truncate text-xs font-medium text-[#F4F4F5]">
                    {pred.pathology}
                  </span>
                  {pred.is_positive ? (
                    <span
                      className={cn(
                        "shrink-0 border px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase tracking-[0.08em]",
                        isHighPos
                          ? "border-[#EF4444]/40 bg-red-500/10 text-[#EF4444]"
                          : "border-[#F59E0B]/40 bg-amber-500/10 text-[#F59E0B]",
                      )}
                    >
                      {isHighPos ? "POS · HIGH" : "POS"}
                    </span>
                  ) : isBorderline ? (
                    <span className="shrink-0 border border-[#27272A] bg-[#111113] px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-[0.08em] text-[#A1A1AA]">
                      BORDERLINE
                    </span>
                  ) : (
                    <span className="shrink-0 font-mono text-[9px] uppercase tracking-[0.08em] text-[#71717A]">
                      NEG
                    </span>
                  )}
                  {isSelected && isUpgradingAll && (
                    <span className="font-mono text-[9px] uppercase tracking-[0.08em] text-[#A1A1AA]">
                      · CAM...
                    </span>
                  )}
                </div>

                <div className="shrink-0 font-mono tabular-nums text-right">
                  <span
                    className={cn(
                      "text-xs font-semibold",
                      pred.is_positive ? "text-[#F59E0B]" : "text-[#F4F4F5]",
                    )}
                  >
                    {probPct.toFixed(1)}%
                  </span>
                  <span className="ml-2 text-[10px] text-[#71717A]">
                    THR {thrPct.toFixed(1)}% · L {pred.raw_logit.toFixed(2)}
                  </span>
                </div>
              </div>

              {/* Razor-Sharp Horizontal Probability Track + Operating Threshold Tick */}
              <div className="relative h-1.5 w-full bg-[#1C1C20]">
                <div
                  style={{ width: `${probPct}%` }}
                  className={cn(
                    "h-full transition-all duration-200",
                    pred.is_positive
                      ? "bg-[#F59E0B]"
                      : isBorderline
                        ? "bg-[#71717A]"
                        : "bg-[#3F3F46]",
                  )}
                />
                <div
                  title={`Operating threshold: ${thrPct.toFixed(1)}%`}
                  style={{ left: `${thrPct}%` }}
                  className="pointer-events-none absolute -top-0.5 -bottom-0.5 w-[2px] bg-[#F4F4F5]"
                />
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}
