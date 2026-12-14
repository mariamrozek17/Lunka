"use client";

import { useLanguage } from "@/context/LanguageContext";
import { OOD_COPY } from "@/lib/i18n";
import type { QualityWarning } from "@/types/analysis";

interface OodWarningAlertProps {
  warnings: QualityWarning[];
}

export function OodWarningAlert({ warnings }: OodWarningAlertProps) {
  const { locale } = useLanguage();

  if (warnings.length === 0) {
    return null;
  }

  return (
    <div
      data-testid="ood-warning-alert"
      className="divide-y divide-[#3A2B0D] border-b border-[#3A2B0D]"
    >
      {warnings.map((w, idx) => {
        const localized = OOD_COPY[w.code]?.[locale];
        return (
          <div
            key={`${w.code}-${idx}`}
            role="alert"
            className="bg-[#141007] px-4 py-2 text-[11px] leading-snug text-amber-100/90"
          >
            <div className="mb-0.5 flex flex-wrap items-center gap-2">
              <span className="inline-block border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase tracking-[0.08em] text-[#F59E0B]">
                {w.code}
              </span>
              {localized && (
                <span className="font-medium text-amber-200">{localized.title}</span>
              )}
            </div>
            <span className="block text-amber-100/80">
              {localized ? localized.description : w.message}
            </span>
          </div>
        );
      })}
    </div>
  );
}
