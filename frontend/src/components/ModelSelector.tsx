"use client";

import { useLanguage } from "@/context/LanguageContext";
import { getShortModelLabel, type Locale } from "@/lib/i18n";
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
  onTriggerUpload: () => void;
  isBusy?: boolean;
  explainClasses: ExplainClassesMode;
  onExplainClassesChange: (mode: ExplainClassesMode) => void;
  colormap: HeatmapColormap;
  onColormapChange: (cmap: HeatmapColormap) => void;
  disabled?: boolean;
}

const CONTROL_SELECT_CLASS =
  "h-7 rounded border border-[#222225] bg-[#111113] px-2 font-mono text-xs text-[#F4F4F5] whitespace-nowrap focus:border-[#52525B] focus:outline-none disabled:cursor-not-allowed disabled:opacity-45";

export function ModelSelector({
  models,
  selectedModelId,
  onSelectModel,
  onTriggerUpload,
  isBusy = false,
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
      className="flex flex-wrap items-center justify-between gap-2 border-b border-[#222225] bg-[#09090B] px-3 py-1.5 min-h-[44px] sm:px-4 md:flex-nowrap"
    >
      {/* Left: Crisp LUNKA Wordmark */}
      <div className="flex shrink-0 items-center">
        <span className="text-xs font-semibold tracking-[0.16em] text-[#F4F4F5]">LUNKA</span>
      </div>

      {/* Right: Upload Button + Uniform Monochrome <select> Controls */}
      <div className="flex flex-wrap items-center justify-end gap-1.5 md:flex-nowrap lg:gap-2">
        <button
          type="button"
          disabled={isBusy}
          data-testid="header-upload-btn"
          onClick={onTriggerUpload}
          className="h-7 shrink-0 whitespace-nowrap rounded border border-[#222225] bg-[#111113] px-2.5 font-mono text-xs text-[#F4F4F5] transition hover:border-[#3F3F46] hover:bg-[#18181B] disabled:cursor-not-allowed disabled:opacity-45"
        >
          {t.uploadBtn}
        </button>

        {/* Model Selector */}
        <select
          aria-label={t.backboneGroupLabel}
          data-testid="model-select"
          disabled={disabled || models.length === 0}
          value={models.length > 0 ? selectedModelId : ""}
          onChange={(e) => {
            if (e.target.value) {
              onSelectModel(e.target.value);
            }
          }}
          className={cn(CONTROL_SELECT_CLASS, "max-w-[185px]")}
        >
          {models.length > 0 ? (
            models.map((m) => {
              const goldAuroc = m.benchmark_metrics.gold_test_macro_auroc;
              const label = getShortModelLabel(m.model_id, m.display_name, locale);
              const text =
                goldAuroc != null ? `${label} · ${goldAuroc.toFixed(3)}` : label;
              return (
                <option key={m.model_id} value={m.model_id} disabled={!m.is_loaded}>
                  {text}
                </option>
              );
            })
          ) : (
            <option value="" disabled>
              {t.loadingBackbones}
            </option>
          )}
        </select>

        {/* Grad-CAM++ Scope Selector */}
        <select
          aria-label={t.scopeGroupLabel}
          data-testid="explain-mode-select"
          disabled={disabled}
          value={explainClasses}
          onChange={(e) => onExplainClassesChange(e.target.value as ExplainClassesMode)}
          className={CONTROL_SELECT_CLASS}
        >
          <option value="positive_or_top1">{t.scopeTop1Pos}</option>
          <option value="all">{t.scopeAll5}</option>
          <option value="none">{t.scopeOff}</option>
        </select>

        {/* Colormap Selector */}
        <select
          aria-label={t.colormapAriaLabel}
          data-testid="colormap-select"
          disabled={disabled}
          value={colormap}
          onChange={(e) => onColormapChange(e.target.value as HeatmapColormap)}
          className={cn(CONTROL_SELECT_CLASS, "uppercase")}
        >
          <option value="inferno">{t.colormaps.inferno}</option>
          <option value="turbo">{t.colormaps.turbo}</option>
          <option value="jet">{t.colormaps.jet}</option>
        </select>

        {/* Language Selector */}
        <select
          aria-label={t.languageGroupLabel}
          data-testid="lang-select"
          value={locale}
          onChange={(e) => setLocale(e.target.value as Locale)}
          className={cn(CONTROL_SELECT_CLASS, "uppercase")}
        >
          <option value="pl">PL</option>
          <option value="en">EN</option>
        </select>
      </div>
    </header>
  );
}
