"use client";

import { useState } from "react";
import { Check, Copy, FileText, ShieldAlert } from "lucide-react";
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
    <section
      aria-label="Automated XAI-Grounded Clinical Description"
      data-testid="description-panel"
      className="rounded-2xl border border-slate-800 bg-[#111827] p-4 shadow-md"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FileText className="h-4 w-4 text-sky-400" />
          <h3 className="text-sm font-semibold text-slate-100">
            Automated XAI-Grounded Structured Summary
          </h3>
          <span className="rounded-md border border-sky-500/30 bg-sky-950/50 px-2 py-0.5 font-mono text-[10px] font-medium text-sky-300">
            Deterministic XAI Template
          </span>
        </div>

        <button
          type="button"
          data-testid="copy-report-btn"
          onClick={() => void handleCopyReport()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:border-slate-600 hover:bg-slate-800"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5 text-emerald-400" />
              Copied with Disclaimer
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5 text-slate-400" />
              Copy Report
            </>
          )}
        </button>
      </div>

      <div className="space-y-3 text-xs leading-relaxed text-slate-300">
        <div className="rounded-xl border border-slate-800/90 bg-slate-900/60 p-3">
          <p className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Summary
          </p>
          <p className="text-slate-100">{description.summary}</p>
        </div>

        <div className="rounded-xl border border-slate-800/90 bg-slate-900/60 p-3">
          <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Findings &amp; Grad-CAM++ Regional Attention
          </p>
          <ul className="list-disc space-y-1.5 pl-4 text-slate-200">
            {description.findings.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </div>

        <div className="rounded-xl border border-slate-800/90 bg-slate-900/60 p-3">
          <p className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Impression
          </p>
          <p className="text-slate-100">{description.impression}</p>
        </div>

        <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/30 bg-amber-950/35 p-3 text-[11px] text-amber-200/95">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <p>{description.limitations_notice}</p>
        </div>
      </div>
    </section>
  );
}
