"use client";

import { Cpu, Clock, Hash } from "lucide-react";
import type { InferenceMetadata, ModelUsed } from "@/types/analysis";

interface InferenceTelemetryBarProps {
  requestId: string;
  timestampUtc: string;
  modelUsed: ModelUsed;
  metadata: InferenceMetadata;
}

export function InferenceTelemetryBar({
  requestId,
  timestampUtc,
  modelUsed,
  metadata,
}: InferenceTelemetryBarProps) {
  return (
    <div
      data-testid="inference-telemetry-bar"
      className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#111827] px-4 py-3 text-xs text-slate-400"
    >
      <div className="flex flex-wrap items-center gap-4">
        <span className="inline-flex items-center gap-1.5 text-slate-200">
          <Cpu className="h-3.5 w-3.5 text-emerald-400" />
          <span className="font-mono font-medium">{metadata.device}</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <Clock className="h-3.5 w-3.5 text-sky-400" />
          <span>
            Total:{" "}
            <strong className="font-mono text-slate-200">
              {metadata.total_latency_ms.toFixed(1)} ms
            </strong>
          </span>
          <span className="hidden text-slate-500 md:inline">
            (Pre {metadata.preprocessing_ms.toFixed(1)} ms · Fwd{" "}
            {metadata.forward_pass_ms.toFixed(1)} ms · CAM {metadata.gradcam_ms.toFixed(1)} ms ·
            Desc {metadata.description_ms.toFixed(2)} ms)
          </span>
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-slate-500">
        <span>
          {modelUsed.model_id} v{modelUsed.version}
        </span>
        <span className="inline-flex items-center gap-1">
          <Hash className="h-3 w-3" />
          {requestId}
        </span>
        <span className="hidden lg:inline">{timestampUtc}</span>
      </div>
    </div>
  );
}
