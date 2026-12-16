"use client";

import { useLanguage } from "@/context/LanguageContext";
import { buildLocalizedReport } from "@/lib/i18n";
import type { HeatmapEntry, ModelUsed, Prediction } from "@/types/analysis";

interface DescriptionPanelProps {
  modelUsed: ModelUsed;
  predictions: Prediction[];
  heatmaps: Record<string, HeatmapEntry>;
  calibrationMethod: string;
}

export function DescriptionPanel({
  modelUsed,
  predictions,
  heatmaps,
  calibrationMethod,
}: DescriptionPanelProps) {
  const { locale, t } = useLanguage();

  const report = buildLocalizedReport(
    {
      modelUsed,
      predictions,
      heatmaps,
      calibrationMethod,
    },
    locale,
  );

  return (
    <section aria-label={t.reportHeading} data-testid="description-panel">
      <div className="flex items-center justify-between gap-2 border-b border-[#222225] bg-[#111113]/50 px-4 py-2">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[#A1A1AA]">
          {t.reportHeading}
        </span>
      </div>

      <div className="divide-y divide-[#222225] text-xs leading-relaxed text-[#D4D4D8]">
        <div className="px-4 py-3">
          <p className="mb-1 font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
            {t.summaryHeading}
          </p>
          <p className="text-[#F4F4F5]">{report.summary}</p>
        </div>

        <div className="px-4 py-3">
          <p className="mb-1.5 font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
            {t.findingsHeading}
          </p>
          <ul className="list-disc space-y-1 pl-4 text-[#D4D4D8]">
            {report.findings.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </div>

        <div className="px-4 py-3">
          <p className="mb-1 font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
            {t.impressionHeading}
          </p>
          <p className="text-[#F4F4F5]">{report.impression}</p>
        </div>
      </div>
    </section>
  );
}
