"use client";

import { useLanguage } from "@/context/LanguageContext";
import { getShortModelLabel } from "@/lib/i18n";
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
  const { locale, setLocale, t } = useLanguage();

  return (
    <header
      aria-label={t.headerAriaLabel}
      className="flex flex-wrap items-center justify-between gap-2 border-b border-[#222225] bg-[#09090B] px-3 py-1.5 min-h-[44px] sm:px-4"
    >
      {/* Left: Crisp LUNKA Wordmark */}
      <div className="flex items-center">
        <span className="text-xs font-semibold tracking-[0.16em] text-[#F4F4F5]">LUNKA</span>
      </div>

      {/* Center: Compact Segmented Backbone Switcher */}
      <div
        role="group"
        aria-label={t.backboneGroupLabel}
        className="inline-flex flex-wrap items-center divide-x divide-[#222225] rounded border border-[#222225] bg-[#111113]"
      >
        {models.length > 0 ? (
          models.map((m) => {
            const active = m.model_id === selectedModelId;
            const goldAuroc = m.benchmark_metrics.gold_test_macro_auroc;
            const label = getShortModelLabel(m.model_id, m.display_name, locale);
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
            {t.loadingBackbones}
          </span>
        )}
      </div>

      {/* Right: Grad-CAM++ Scope, Colormap & Language Switcher */}
      <div className="flex flex-wrap items-center gap-2">
        <div
          role="group"
          aria-label={t.scopeGroupLabel}
          className="inline-flex items-center divide-x divide-[#222225] rounded border border-[#222225] bg-[#111113]"
        >
          {(
            [
              { value: "positive_or_top1", label: t.scopeTop1Pos },
              { value: "all", label: t.scopeAll5 },
              { value: "none", label: t.scopeOff },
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
          aria-label={t.colormapAriaLabel}
          data-testid="colormap-select"
          disabled={disabled}
          value={colormap}
          onChange={(e) => onColormapChange(e.target.value as HeatmapColormap)}
          className="rounded border border-[#222225] bg-[#111113] px-2 py-1 font-mono text-[10px] uppercase tracking-[0.06em] text-[#F4F4F5] focus:border-[#52525B] focus:outline-none"
        >
          <option value="inferno">{t.colormaps.inferno}</option>
          <option value="turbo">{t.colormaps.turbo}</option>
          <option value="jet">{t.colormaps.jet}</option>
        </select>

        <div
          role="group"
          aria-label={t.languageGroupLabel}
          className="inline-flex items-center divide-x divide-[#222225] rounded border border-[#222225] bg-[#111113]"
        >
          {(["pl", "en"] as const).map((lang) => (
            <button
              key={lang}
              type="button"
              data-testid={`lang-toggle-${lang}`}
              aria-pressed={locale === lang}
              onClick={() => setLocale(lang)}
              className={cn(
                "px-2 py-1 font-mono text-[10px] uppercase tracking-[0.06em] transition",
                locale === lang
                  ? "bg-[#1F1F24] font-semibold text-[#F4F4F5]"
                  : "text-[#71717A] hover:bg-[#18181B] hover:text-[#A1A1AA]",
              )}
            >
              {lang.toUpperCase()}
            </button>
          ))}
        </div>
      </div>
    </header>
  );
}
