"use client";

import { useDisclaimer } from "@/components/DisclaimerContext";

export function DisclaimerBanner() {
  const { disclaimer } = useDisclaimer();

  return (
    <div
      role="region"
      aria-label="Regulatory Medical Disclaimer"
      data-testid="disclaimer-banner"
      title={`${disclaimer.title}: ${disclaimer.message}`}
      className="sticky top-0 z-40 w-full border-b border-amber-500/25 bg-[#120E06] px-3 py-1 text-[11px] leading-tight text-amber-100/90 sm:px-4"
    >
      <div className="flex items-center gap-2 overflow-hidden">
        <span className="shrink-0 border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[#F59E0B]">
          {disclaimer.regulatory_classification.replaceAll("_", " ")}
        </span>
        <span className="shrink-0 font-semibold text-amber-200">{disclaimer.title}:</span>
        <span className="truncate text-amber-100/80">{disclaimer.message}</span>
      </div>
    </div>
  );
}
