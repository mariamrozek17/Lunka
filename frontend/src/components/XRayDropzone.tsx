"use client";

import React, { useRef, useState } from "react";
import { Upload } from "lucide-react";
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

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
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
    <div
      data-testid="workspace-empty-state"
      className="flex flex-1 min-h-[380px] flex-col items-center justify-center bg-black p-6"
    >
      <div className="w-full max-w-md space-y-4">
        <div
          role="button"
          tabIndex={0}
          data-testid="xray-dropzone"
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => !isLoading && inputRef.current?.click()}
          onKeyDown={(e) => {
            if ((e.key === "Enter" || e.key === " ") && !isLoading) {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          className={cn(
            "flex cursor-pointer flex-col items-center justify-center rounded border border-dashed px-6 py-10 text-center transition",
            isDragging
              ? "border-[#F4F4F5] bg-[#111113]"
              : "border-[#27272A] bg-[#09090B] hover:border-[#52525B] hover:bg-[#111113]/60",
            isLoading && "cursor-wait opacity-60",
          )}
        >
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

          <Upload className="mb-3 h-5 w-5 text-[#A1A1AA]" />
          <p className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
            {t.dropzoneHint}
          </p>
          <p className="mt-1.5 text-sm font-medium text-[#F4F4F5]">{t.dropzoneTitle}</p>
          <p className="mt-1 font-mono text-[11px] text-[#71717A]">{t.dropzoneSub}</p>
          {activeFilename && (
            <span className="mt-3 border border-[#222225] bg-[#111113] px-2 py-0.5 font-mono text-[10px] text-[#A1A1AA]">
              {activeFilename}
            </span>
          )}
        </div>

        {clientError && (
          <div
            role="alert"
            data-testid="dropzone-client-error"
            className="border border-[#EF4444]/40 bg-[#1A0D0E] px-3 py-2 font-mono text-[11px] text-red-300"
          >
            {clientError}
          </div>
        )}

        <div>
          <p className="mb-2 text-center font-mono text-[10px] uppercase tracking-[0.12em] text-[#71717A]">
            {t.presetsHeading}
          </p>
          <div className="grid grid-cols-3 gap-2">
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
                    "rounded border px-2.5 py-2 text-left transition",
                    isSelected
                      ? "border-[#F4F4F5] bg-[#18181B] text-[#F4F4F5]"
                      : "border-[#222225] bg-[#111113] text-[#A1A1AA] hover:border-[#3F3F46] hover:text-[#F4F4F5]",
                    (isLoading || Boolean(loadingPresetId)) && "cursor-not-allowed opacity-50",
                  )}
                >
                  <span className="block text-[11px] font-medium text-[#F4F4F5]">
                    {isFetching ? t.presetLoading : (localized?.label ?? preset.label)}
                  </span>
                  <span className="mt-0.5 block truncate font-mono text-[10px] text-[#71717A]">
                    {localized?.subtitle ?? preset.subtitle}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
