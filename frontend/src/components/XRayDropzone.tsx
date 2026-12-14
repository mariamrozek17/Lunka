"use client";

import React, { useRef, useState } from "react";
import { useLanguage } from "@/context/LanguageContext";
import { PRESET_COPY } from "@/lib/i18n";
import {
  SAMPLE_PRESETS,
  fetchSamplePresetFile,
  validateClientXRayFile,
} from "@/lib/samples";
import { cn } from "@/lib/utils";
import type { SamplePreset } from "@/types/analysis";

interface XRayDropzoneProps {
  activeFilename: string | null;
  activePresetId: string | null;
  isLoading: boolean;
  onFileSelected: (file: File, presetId: string | null) => void;
}

export function XRayDropzone({
  activeFilename,
  activePresetId,
  isLoading,
  onFileSelected,
}: XRayDropzoneProps) {
  const { locale, t } = useLanguage();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [clientError, setClientError] = useState<string | null>(null);
  const [loadingPresetId, setLoadingPresetId] = useState<string | null>(null);

  const handleFile = (file: File) => {
    const err = validateClientXRayFile(file, locale);
    if (err) {
      setClientError(err);
      return;
    }
    setClientError(null);
    onFileSelected(file, null);
  };

  const handleDrop = (e: React.DragEvent<HTMLElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (isLoading) return;
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) {
      handleFile(dropped);
    }
  };

  const handlePresetClick = async (preset: SamplePreset) => {
    if (isLoading || loadingPresetId) return;
    setClientError(null);
    setLoadingPresetId(preset.id);
    const localizedLabel = PRESET_COPY[preset.id]?.[locale]?.label ?? preset.label;
    try {
      const file = await fetchSamplePresetFile(preset);
      onFileSelected(file, preset.id);
    } catch {
      setClientError(t.presetFetchError(localizedLabel));
    } finally {
      setLoadingPresetId(null);
    }
  };

  return (
    <section
      aria-label={t.standbyStatus}
      data-testid="workspace-empty-state"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
          setIsDragging(false);
        }
      }}
      onDrop={handleDrop}
      className={cn(
        "relative flex flex-1 min-h-[380px] flex-col items-center justify-center overflow-hidden bg-black p-6 transition-colors",
        isDragging && "bg-[#0A0A0C] ring-1 ring-inset ring-[#F59E0B]/70",
      )}
    >
      {/* Ultra-faint PACS viewport calibration crosshairs */}
      <div aria-hidden="true" className="pointer-events-none absolute inset-0">
        <div className="absolute inset-x-0 top-1/2 h-px bg-[#18181B]" />
        <div className="absolute inset-y-0 left-1/2 w-px bg-[#18181B]" />
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,.png,.jpg,.jpeg"
        data-testid="xray-file-input"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) {
            handleFile(file);
          }
          e.target.value = "";
        }}
      />

      <div
        data-testid="xray-dropzone"
        className="relative z-10 flex max-w-2xl flex-col items-center bg-black/80 px-6 py-5 text-center"
      >
        <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[#71717A]">
          {t.standbyStatus}
        </p>

        <button
          type="button"
          disabled={isLoading}
          data-testid="standby-upload-btn"
          onClick={() => inputRef.current?.click()}
          className={cn(
            "mt-4 border border-[#3F3F46] bg-[#111113] px-5 py-2.5 text-xs font-medium text-[#F4F4F5] transition hover:border-[#F4F4F5] hover:bg-[#18181B]",
            isLoading && "cursor-wait opacity-50",
          )}
        >
          {t.loadRadiographBtn}
        </button>

        {activeFilename && (
          <span className="mt-3 border border-[#222225] bg-[#111113] px-2 py-0.5 font-mono text-[10px] text-[#A1A1AA]">
            {activeFilename}
          </span>
        )}

        <div className="mt-6 flex flex-wrap items-center justify-center gap-2">
          <span className="font-mono text-[10px] uppercase tracking-[0.1em] text-[#71717A]">
            {t.referenceCasesLabel}
          </span>
          {SAMPLE_PRESETS.map((preset) => {
            const isSelected = activePresetId === preset.id;
            const isFetching = loadingPresetId === preset.id;
            const localized = PRESET_COPY[preset.id]?.[locale];
            return (
              <button
                key={preset.id}
                type="button"
                disabled={isLoading || Boolean(loadingPresetId)}
                data-testid={`sample-preset-${preset.id}`}
                onClick={() => void handlePresetClick(preset)}
                className={cn(
                  "whitespace-nowrap border px-2.5 py-1 font-mono text-[11px] transition",
                  isSelected
                    ? "border-[#F4F4F5] bg-[#1F1F24] text-[#F4F4F5]"
                    : "border-[#222225] bg-[#09090B] text-[#A1A1AA] hover:border-[#3F3F46] hover:text-[#F4F4F5]",
                  (isLoading || Boolean(loadingPresetId)) && "cursor-not-allowed opacity-50",
                )}
              >
                {isFetching ? t.presetLoading : (localized?.label ?? preset.label)}
              </button>
            );
          })}
        </div>

        {clientError && (
          <div
            role="alert"
            data-testid="dropzone-client-error"
            className="mt-4 border border-[#EF4444]/40 bg-[#1A0D0E] px-3 py-2 font-mono text-[11px] text-red-300"
          >
            {clientError}
          </div>
        )}
      </div>
    </section>
  );
}
