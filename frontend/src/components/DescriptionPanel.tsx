"use client";

import { useState } from "react";
import type { Description, Disclaimer } from "@/types/analysis";

interface DescriptionPanelProps {
  description: Description;
  disclaimer: Disclaimer;
  modelDisplayName: string;
}

export function DescriptionPanel({
  description,
  disclaimer,
  modelDisplayName,
}: DescriptionPanelProps) {
  const [copied, setCopied] = useState(false);

  const handleCopyReport = async () => {
    const formatted = [
      `[RESEARCH & EDUCATIONAL OUTPUT ONLY — NOT A CLINICAL RADIOLOGY REPORT]`,
      `Model: ${modelDisplayName} | Mode: ${description.generator_mode}`,
      ``,
      `SUMMARY:`,
      description.summary,
      ``,
      `FINDINGS & XAI SPATIAL FOCUS:`,
      ...description.findings.map((f) => `- ${f}`),
      ``,
      `IMPRESSION:`,
      description.impression,
      ``,
      `LIMITATIONS & DISCLAIMER:`,
      description.limitations_notice,
      `${disclaimer.title}: ${disclaimer.message}`,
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
    <section aria-label="Structured XAI Readout" data-testid="description-panel">
      <div className="flex items-center justify-between gap-2 border-b border-[#222225] bg-[#111113]/50 px-4 py-2">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[#A1A1AA]">
          Structured XAI Readout · Deterministic
        </span>
        <button
          type="button"
          data-testid="copy-report-btn"
          onClick={() => void handleCopyReport()}
          className="rounded border border-[#222225] bg-[#09090B] px-2 py-0.5 font-mono text-[10px] uppercase tracking-[0.08em] text-[#A1A1AA] transition hover:border-[#3F3F46] hover:text-[#F4F4F5]"
        >
          {copied ? "Copied w/ Disclaimer" : "Copy Report"}
        </button>
      </div>

      <div className="divide-y divide-[#222225] text-xs leading-relaxed text-[#D4D4D8]">
        <div className="px-4 py-3">
          <p className="mb-1 font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
            Summary
          </p>
          <p className="text-[#F4F4F5]">{description.summary}</p>
        </div>

        <div className="px-4 py-3">
          <p className="mb-1.5 font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
            Findings &amp; Regional Attention
          </p>
          <ul className="list-disc space-y-1 pl-4 text-[#D4D4D8]">
            {description.findings.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </div>

        <div className="px-4 py-3">
          <p className="mb-1 font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
            Impression
          </p>
          <p className="text-[#F4F4F5]">{description.impression}</p>
        </div>

        <div className="px-4 py-2.5 text-[11px] leading-snug text-[#71717A]">
          <span className="mr-1.5 font-mono text-[10px] uppercase tracking-[0.1em] text-[#F59E0B]">
            Limitation:
          </span>
          {description.limitations_notice}
        </div>
      </div>
    </section>
  );
}
