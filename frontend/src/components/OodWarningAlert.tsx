"use client";

import type { QualityWarning } from "@/types/analysis";

interface OodWarningAlertProps {
  warnings: QualityWarning[];
}

export function OodWarningAlert({ warnings }: OodWarningAlertProps) {
  if (warnings.length === 0) {
    return null;
  }

  return (
    <div data-testid="ood-warning-alert" className="divide-y divide-[#3A2B0D] border-b border-[#3A2B0D]">
      {warnings.map((w, idx) => (
        <div
          key={`${w.code}-${idx}`}
          role="alert"
          className="bg-[#141007] px-4 py-2 text-[11px] leading-snug text-amber-100/90"
        >
          <span className="mr-2 inline-block border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase tracking-[0.08em] text-[#F59E0B]">
            {w.code}
          </span>
          <span>{w.message}</span>
        </div>
      ))}
    </div>
  );
}
