"use client";

import { useLanguage } from "@/context/LanguageContext";
import { PRESET_COPY, getShortModelLabel } from "@/lib/i18n";
import { SAMPLE_PRESETS } from "@/lib/samples";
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
  activePresetId: string | null;
  activeFilename: string | null;
  onSelectPreset: (presetId: string) => void;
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
  activePresetId,
  activeFilename,
  onSelectPreset,
  onTriggerUpload,
  isBusy = false,
  explainClasses,
  onExplainClassesChange,
  colormap,
  onColormapChange,
  disabled = false,
}: ModelSelectorProps) {
  const { locale, setLocale, t } = useLanguage();

  const studySelectValue = activePresetId ?? (activeFilename ? "__custom__" : "");

  return (
    <header
      aria-label={t.headerAriaLabel}
      className="flex flex-wrap items-center justify-between gap-2 border-b border-[#222225] bg-[#09090B] px-3 py-1.5 min-h-[44px] sm:px-4 md:flex-nowrap"
    >
      {/* Left: Crisp LUNKA Wordmark */}
      <div className="flex shrink-0 items-center">
        <span className="text-xs font-semibold tracking-[0.16em] text-[#F4F4F5]">LUNKA</span>
      </div>

      {/* Right: Consolidated Study, Upload, Model, XAI Scope, Colormap & PL/EN Controls */}
      <div className="flex flex-wrap items-center justify-end gap-1.5 md:flex-nowrap lg:gap-2">
        {/* Predefined Validation Study Dropdown */}
        <select
          aria-label={t.studySelectLabel}
          data-testid="study-preset-select"
          disabled={isBusy}
          value={studySelectValue}
          onChange={(e) => {
            const val = e.target.value;
            if (val && val !== "__custom__") {
              onSelectPreset(val);
            }
          }}
          className={cn(CONTROL_SELECT_CLASS, "max-w-[180px] truncate")}
        >
          {!activePresetId && !activeFilename && (
            <option value="" disabled>
              {t.studyPlaceholder}
            </option>
          )}
          {!activePresetId && activeFilename && (
            <option value="__custom__" disabled>
              {activeFilename}
            </option>
          )}
          {SAMPLE_PRESETS.map((preset) => {
            const localized = PRESET_COPY[preset.id]?.[locale];
            return (
              <option key={preset.id} value={preset.id}>
                {localized?.compactLabel ?? preset.label}
              </option>
            );
          })}
        </select>

        {/* Single Upload Button */}
        <button
          type="button"
          disabled={isBusy}
          data-testid="header-upload-btn"
          onClick={onTriggerUpload}
          className="h-7 shrink-0 whitespace-nowrap rounded border border-[#222225] bg-[#111113] px-2.5 font-mono text-xs text-[#F4F4F5] transition hover:border-[#3F3F46] hover:bg-[#18181B] disabled:cursor-not-allowed disabled:opacity-45"
        >
          {t.uploadBtn}
        </button>

        {/* Compact Model Dropdown */}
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

        {/* Grad-CAM++ Scope Segmented Control */}
        <div
          role="group"
          aria-label={t.scopeGroupLabel}
          className="inline-flex h-7 shrink-0 items-stretch divide-x divide-[#222225] rounded border border-[#222225] bg-[#111113]"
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
                "whitespace-nowrap px-2 font-mono text-xs transition",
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

        {/* Colormap Dropdown */}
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

        {/* PL | EN Language Switcher */}
        <div
          role="group"
          aria-label={t.languageGroupLabel}
          className="inline-flex h-7 shrink-0 items-stretch divide-x divide-[#222225] rounded border border-[#222225] bg-[#111113]"
        >
          {(["pl", "en"] as const).map((lang) => (
            <button
              key={lang}
              type="button"
              data-testid={`lang-toggle-${lang}`}
              aria-pressed={locale === lang}
              onClick={() => setLocale(lang)}
              className={cn(
                "whitespace-nowrap px-2 font-mono text-xs uppercase transition",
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
