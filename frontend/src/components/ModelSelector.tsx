"use client";

import { cn } from "@/lib/utils";
import type {
  ExplainClassesMode,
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
  disabled?: boolean;
}

const SHORT_MODEL_LABELS: Record<string, string> = {
  swin_tiny_chexpert: "Swin-Tiny",
  densenet121_chexpert: "DenseNet-121",
  xrv_densenet121_chex: "XRV Ref",
};

export function ModelSelector({
  models,
  selectedModelId,
  onSelectModel,
  explainClasses,
  onExplainClassesChange,
  colormap,
  onColormapChange,
  disabled = false,
}: ModelSelectorProps) {
  return (
    <header
      aria-label="Workstation Header and Model Controls"
      className="flex flex-wrap items-center justify-between gap-2 border-b border-[#222225] bg-[#09090B] px-3 py-1.5 min-h-[44px] sm:px-4"
    >
      {/* Left: Crisp LUNKA Wordmark */}
      <div className="flex items-center">
        <span className="text-xs font-semibold tracking-[0.16em] text-[#F4F4F5]">LUNKA</span>
      </div>

      {/* Center: Compact Segmented Backbone Switcher */}
      <div
        role="group"
        aria-label="Neural Network Backbone"
        className="inline-flex flex-wrap items-center divide-x divide-[#222225] rounded border border-[#222225] bg-[#111113]"
      >
        {models.length > 0 ? (
          models.map((m) => {
            const active = m.model_id === selectedModelId;
            const goldAuroc = m.benchmark_metrics.gold_test_macro_auroc;
            const label = SHORT_MODEL_LABELS[m.model_id] ?? m.display_name;
            return (
              <button
                key={m.model_id}
                type="button"
                disabled={disabled || !m.is_loaded}
                data-testid={`model-tab-${m.model_id}`}
                onClick={() => onSelectModel(m.model_id)}
                className={cn(
                  "flex items-center gap-1.5 px-2.5 py-1 text-[11px] transition",
                  active
                    ? "bg-[#1F1F24] font-medium text-[#F4F4F5]"
                    : "text-[#A1A1AA] hover:bg-[#18181B] hover:text-[#F4F4F5]",
                  (disabled || !m.is_loaded) && "cursor-not-allowed opacity-45",
                )}
              >
                <span>{label}</span>
                {goldAuroc != null && (
                  <span className="font-mono tabular-nums text-[10px] text-[#71717A]">
                    · {goldAuroc.toFixed(3)}
                  </span>
                )}
              </button>
            );
          })
        ) : (
          <span className="px-3 py-1 font-mono text-[10px] text-[#71717A]">
            LOADING BACKBONES...
          </span>
        )}
      </div>

      {/* Right: Grad-CAM++ Scope, Colormap & Hardware Status */}
      <div className="flex flex-wrap items-center gap-2">
        <div
          role="group"
          aria-label="Grad-CAM++ Scope"
          className="inline-flex items-center divide-x divide-[#222225] rounded border border-[#222225] bg-[#111113]"
        >
          {(
            [
              { value: "positive_or_top1", label: "Top-1/Pos" },
              { value: "all", label: "All 5" },
              { value: "none", label: "Off" },
            ] as const
          ).map((opt) => (
            <button
              key={opt.value}
              type="button"
              disabled={disabled}
              data-testid={`explain-mode-${opt.value}`}
              onClick={() => onExplainClassesChange(opt.value)}
              className={cn(
                "px-2 py-1 font-mono text-[10px] uppercase tracking-[0.06em] transition",
                explainClasses === opt.value
                  ? "bg-[#1F1F24] font-semibold text-[#F4F4F5]"
                  : "text-[#71717A] hover:bg-[#18181B] hover:text-[#A1A1AA]",
                disabled && "cursor-not-allowed opacity-45",
              )}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <select
          aria-label="Heatmap Colormap"
          data-testid="colormap-select"
          disabled={disabled}
          value={colormap}
          onChange={(e) => onColormapChange(e.target.value as HeatmapColormap)}
          className="rounded border border-[#222225] bg-[#111113] px-2 py-1 font-mono text-[10px] uppercase tracking-[0.06em] text-[#F4F4F5] focus:border-[#52525B] focus:outline-none"
        >
          <option value="inferno">Inferno</option>
          <option value="turbo">Turbo</option>
          <option value="jet">Jet</option>
        </select>
      </div>
    </header>
  );
}
