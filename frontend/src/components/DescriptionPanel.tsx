"use client";

import { useState } from "react";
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
  const [copied, setCopied] = useState(false);

  const report = buildLocalizedReport(
    {
      modelUsed,
      predictions,
      heatmaps,
      calibrationMethod,
    },
    locale,
  );

  const handleCopyReport = async () => {
    const formatted = [
      t.copyDisclaimerBanner,
      `${t.copyModelLabel}: ${report.modelLabel}`,
      ``,
      `${t.summaryHeading}:`,
      report.summary,
      ``,
      `${t.findingsHeading}:`,
      ...report.findings.map((f) => `- ${f}`),
      ``,
      `${t.impressionHeading}:`,
      report.impression,
      ``,
      `${t.copyDisclaimerHeader}:`,
      report.limitationsNotice,
      `${t.copyDefaultDisclaimerTitle}: ${t.copyDefaultDisclaimerMsg}`,
    ].join("\n");

    try {
      await navigator.clipboard.writeText(formatted);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard API restricted in insecure context
    }
  };

  return (
    <section aria-label={t.reportHeading} data-testid="description-panel">
      <div className="flex items-center justify-between gap-2 border-b border-[#222225] bg-[#111113]/50 px-4 py-2">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[#A1A1AA]">
          {t.reportHeading}
        </span>
        <button
          type="button"
          data-testid="copy-report-btn"
          onClick={() => void handleCopyReport()}
          className="rounded border border-[#222225] bg-[#09090B] px-2 py-0.5 font-mono text-[10px] uppercase tracking-[0.08em] text-[#A1A1AA] transition hover:border-[#3F3F46] hover:text-[#F4F4F5]"
        >
          {copied ? t.copiedReport : t.copyReport}
        </button>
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

        <div className="px-4 py-2.5 text-[11px] leading-snug text-[#71717A]">
          <span className="mr-1.5 font-mono text-[10px] uppercase tracking-[0.1em] text-[#F59E0B]">
            {t.limitationPrefix}
          </span>
          {report.limitationsNotice}
        </div>
      </div>
    </section>
  );
}
