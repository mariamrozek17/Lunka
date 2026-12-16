"use client";

import { useLanguage } from "@/context/LanguageContext";
import { buildLocalizedSummary } from "@/lib/i18n";
import type { HeatmapEntry, Prediction } from "@/types/analysis";

interface DescriptionPanelProps {
  predictions: Prediction[];
  heatmaps: Record<string, HeatmapEntry>;
}

export function DescriptionPanel({
  predictions,
  heatmaps,
}: DescriptionPanelProps) {
  const { locale, t } = useLanguage();
  const summaryText = buildLocalizedSummary({ predictions, heatmaps }, locale);

  return (
    <section aria-label={t.reportHeading} data-testid="description-panel">
      <div className="flex items-center justify-between gap-2 border-b border-[#222225] bg-[#111113]/50 px-4 py-2">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[#A1A1AA]">
          {t.reportHeading}
        </span>
      </div>

      <div className="px-4 py-3 text-xs leading-relaxed text-[#F4F4F5]">
        <p>{summaryText}</p>
      </div>
    </section>
  );
}
