"use client";

import { Activity, Layers, SlidersHorizontal } from "lucide-react";
import { cn } from "@/lib/utils";
import type {
  ExplainClassesMode,
  HealthResponse,
  HeatmapColormap,
  ModelInfo,
} from "@/types/analysis";

interface ModelSelectorProps {
  models: ModelInfo[];
  selectedModelId: string;
  onSelectModel: (modelId: string) => void;
  explainClasses: ExplainClassesMode;
  onExplainClassesChange: (mode: ExplainClassesMode) => void;
  colormap: HeatmapColormap;
  onColormapChange: (cmap: HeatmapColormap) => void;
  health: HealthResponse | null;
  disabled?: boolean;
}

function formatCalibrationLabel(method: string): string {
  if (method === "platt_scaling") {
    return "Platt Scaling";
  }
  if (method === "none_raw_sigmoid") {
    return "Raw Sigmoid";
  }
  return method;
}

export function ModelSelector({
  models,
  selectedModelId,
  onSelectModel,
  explainClasses,
  onExplainClassesChange,
  colormap,
  onColormapChange,
  health,
  disabled = false,
}: ModelSelectorProps) {
  return (
    <section
      aria-label="Model and Explainability Controls"
      className="rounded-2xl border border-slate-800 bg-[#111827] p-4 shadow-md"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-sky-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Neural Network Backbone &amp; Grad-CAM++ Configuration
          </h2>
        </div>

        <div className="flex items-center gap-2 text-xs">
          {health ? (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-950/50 px-2.5 py-1 font-mono text-[11px] text-emerald-300">
              <Activity className="h-3 w-3 text-emerald-400" />
              {health.gpu_name ? `${health.gpu_name} (${health.device})` : health.device}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-[11px] text-slate-400">
              Connecting to API...
            </span>
          )}
        </div>
      </div>

      {/* Model Tabs */}
      <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3">
        {models.map((m) => {
          const active = m.model_id === selectedModelId;
          const goldAuroc = m.benchmark_metrics.gold_test_macro_auroc;
          return (
            <button
              key={m.model_id}
              type="button"
              disabled={disabled || !m.is_loaded}
              data-testid={`model-tab-${m.model_id}`}
              onClick={() => onSelectModel(m.model_id)}
              className={cn(
                "flex flex-col items-start justify-between rounded-xl border p-3 text-left transition",
                active
                  ? "border-sky-500 bg-sky-950/35 shadow-sm"
                  : "border-slate-800 bg-slate-900/60 hover:border-slate-700 hover:bg-slate-900",
                (disabled || !m.is_loaded) && "cursor-not-allowed opacity-60",
              )}
            >
              <div className="mb-1.5 flex w-full items-center justify-between gap-2">
                <span
                  className={cn(
                    "rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider",
                    m.is_reference
                      ? "bg-purple-500/20 text-purple-300"
                      : m.family === "ViT"
                        ? "bg-sky-500/20 text-sky-300"
                        : "bg-teal-500/20 text-teal-300",
                  )}
                >
                  {m.family}
                </span>
                {goldAuroc != null && (
                  <span className="font-mono text-[11px] text-slate-300">
                    Valid AUROC <strong>{goldAuroc.toFixed(3)}</strong>
                  </span>
                )}
              </div>

              <p className="text-xs font-semibold text-slate-100">{m.display_name}</p>

              <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-400">
                <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                  {formatCalibrationLabel(m.calibration_method)}
                </span>
                {!m.is_loaded && (
                  <span className="rounded bg-red-500/20 px-1.5 py-0.5 text-[10px] text-red-300">
                    Not Loaded
                  </span>
                )}
              </div>
            </button>
          );
        })}
      </div>

      {/* XAI Execution Controls */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 font-medium text-slate-300">
            <SlidersHorizontal className="h-3.5 w-3.5 text-slate-400" />
            Grad-CAM++ Scope:
          </span>
          {(
            [
              { value: "positive_or_top1", label: "Positive / Top-1 (Fast)" },
              { value: "all", label: "All 5 Classes" },
              { value: "none", label: "None (Predictions Only)" },
            ] as const
          ).map((opt) => (
            <button
              key={opt.value}
              type="button"
              disabled={disabled}
              data-testid={`explain-mode-${opt.value}`}
              onClick={() => onExplainClassesChange(opt.value)}
              className={cn(
                "rounded-lg border px-2.5 py-1 text-xs font-medium transition",
                explainClasses === opt.value
                  ? "border-sky-500 bg-sky-500/20 text-sky-200"
                  : "border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-700 hover:text-slate-200",
                disabled && "cursor-not-allowed opacity-60",
              )}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="colormap-select" className="text-slate-400">
            Colormap:
          </label>
          <select
            id="colormap-select"
            data-testid="colormap-select"
            disabled={disabled}
            value={colormap}
            onChange={(e) => onColormapChange(e.target.value as HeatmapColormap)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="inferno">Inferno (Perceptual)</option>
            <option value="turbo">Turbo (High Contrast)</option>
            <option value="jet">Jet (Classic)</option>
          </select>
        </div>
      </div>
    </section>
  );
}
