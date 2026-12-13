"use client";

import { ShieldAlert } from "lucide-react";
import { useDisclaimer } from "@/components/DisclaimerContext";

export function DisclaimerBanner() {
  const { disclaimer } = useDisclaimer();

  return (
    <div
      role="region"
      aria-label="Regulatory Medical Disclaimer"
      data-testid="disclaimer-banner"
      className="sticky top-0 z-40 w-full border-b border-amber-500/30 bg-amber-950/90 px-4 py-2.5 text-amber-100 backdrop-blur-md"
    >
      <div className="mx-auto flex max-w-7xl items-start gap-3 sm:items-center">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400 sm:mt-0" />
        <div className="flex flex-1 flex-wrap items-center gap-x-2 gap-y-1 text-xs leading-relaxed">
          <span className="rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-amber-300">
            {disclaimer.regulatory_classification.replaceAll("_", " ")}
          </span>
          <strong className="font-semibold text-amber-200">{disclaimer.title}:</strong>
          <span className="text-amber-100/90">{disclaimer.message}</span>
        </div>
      </div>
    </div>
  );
}
