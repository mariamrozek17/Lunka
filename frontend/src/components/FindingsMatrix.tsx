"use client";

import { useLanguage } from "@/context/LanguageContext";
import { localizePathology } from "@/lib/i18n";
import { cn } from "@/lib/utils";
import type { Prediction } from "@/types/analysis";

interface FindingsMatrixProps {
  predictions: Prediction[];
  calibrationMethod: string;
  thresholdStrategy: string;
  selectedPathology: string;
  onSelectPathology: (pathology: string) => void;
}

export function FindingsMatrix({
  predictions,
  calibrationMethod,
  thresholdStrategy,
  selectedPathology,
  onSelectPathology,
}: FindingsMatrixProps) {
  const { locale, t } = useLanguage();
  const isPlatt = calibrationMethod === "platt_scaling";
  const calLabel = isPlatt ? t.calShortPlatt : t.calShortRaw;
  const thrLabel = thresholdStrategy === "youden_j" ? t.thrShortYouden : t.thrShortXrv;

  return (
    <section
      aria-label={t.findingsHeader}
      data-testid="confidence-chart-panel"
      className="border-b border-[#222225]"
    >
      <div className="flex items-center justify-between gap-2 border-b border-[#222225] bg-[#111113]/50 px-4 py-2">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[#A1A1AA]">
          {t.findingsHeader}
        </span>
        <span
          data-testid="calibration-method-badge"
          className="font-mono text-[10px] uppercase tracking-[0.08em] text-[#71717A]"
        >
          {calLabel} · {thrLabel}
        </span>
      </div>

      <div className="divide-y divide-[#1C1C1F]">
        {predictions.map((pred, idx) => {
          const probPct = Math.min(100, Math.max(0, pred.calibrated_probability * 100));
          const thrPct = Math.min(100, Math.max(0, pred.threshold * 100));
          const isSelected = pred.pathology === selectedPathology;
          const isBorderline =
            !pred.is_positive && pred.calibrated_probability >= pred.threshold * 0.75;
          const localizedName = localizePathology(pred.pathology, locale);

          return (
            <button
              key={pred.pathology}
              type="button"
              aria-pressed={isSelected}
              data-testid={`finding-row-${pred.pathology}`}
              onClick={() => onSelectPathology(pred.pathology)}
              className={cn(
                "block w-full cursor-pointer border-l-2 px-4 py-2.5 text-left transition-colors",
                isSelected
                  ? "border-l-amber-500 bg-[#16161A]"
                  : "border-l-transparent bg-[#09090B] hover:bg-[#121215]",
              )}
            >
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <span className="font-mono tabular-nums text-[10px] text-[#71717A]">
                    [{idx + 1}]
                  </span>
                  <span
                    className={cn(
                      "truncate text-xs",
                      pred.is_positive
                        ? "font-medium text-[#F4F4F5]"
                        : isSelected
                          ? "font-medium text-[#E4E4E7]"
                          : isBorderline
                            ? "font-normal text-[#A1A1AA]"
                            : "font-normal text-[#71717A]",
                    )}
                  >
                    {localizedName}
                  </span>
                </div>

                <div className="shrink-0 font-mono tabular-nums text-right">
                  <span
                    className={cn(
                      "text-xs font-semibold",
                      pred.is_positive
                        ? "text-[#F59E0B]"
                        : isBorderline
                          ? "text-[#D4D4D8]"
                          : "text-[#71717A]",
                    )}
                  >
                    {probPct.toFixed(1)}%
                  </span>
                  <span className="ml-2 text-[10px] text-[#71717A]">
                    {t.thresholdPrefix} {thrPct.toFixed(1)}% · L {pred.raw_logit.toFixed(2)}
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
                  title={t.thresholdTooltip(thrPct.toFixed(1))}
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
