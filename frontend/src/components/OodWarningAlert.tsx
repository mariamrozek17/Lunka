"use client";

import { AlertTriangle, Info } from "lucide-react";
import type { QualityWarning } from "@/types/analysis";

interface OodWarningAlertProps {
  warnings: QualityWarning[];
}

export function OodWarningAlert({ warnings }: OodWarningAlertProps) {
  if (warnings.length === 0) {
    return null;
  }

  return (
    <div data-testid="ood-warning-alert" className="space-y-2">
      {warnings.map((w, idx) => {
        const isWarn = w.severity === "warning";
        return (
          <div
            key={`${w.code}-${idx}`}
            role="alert"
            className={
              isWarn
                ? "flex items-start gap-3 rounded-xl border border-amber-500/40 bg-amber-950/50 p-3.5 text-amber-100"
                : "flex items-start gap-3 rounded-xl border border-sky-500/35 bg-sky-950/40 p-3.5 text-sky-100"
            }
          >
            {isWarn ? (
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            ) : (
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" />
            )}
            <div className="text-xs leading-relaxed">
              <span
                className={
                  isWarn
                    ? "mr-2 inline-block rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-amber-300"
                    : "mr-2 inline-block rounded bg-sky-500/20 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-sky-300"
                }
              >
                {w.code}
              </span>
              <span>{w.message}</span>
            </div>
          </div>
        );
      })}
    </div>
  );
}
