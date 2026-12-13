"use client";

import React, { useRef, useState } from "react";
import { FileImage, Sparkles, UploadCloud, AlertCircle } from "lucide-react";
import { cn } from "@/lib/utils";
import type { SamplePreset } from "@/types/analysis";

export const SAMPLE_PRESETS: SamplePreset[] = [
  {
    id: "effusion",
    label: "Pleural Effusion",
    subtitle: "Consensus: Pleural Effusion",
    filename: "sample_effusion.jpg",
    url: "/samples/sample_effusion.jpg",
  },
  {
    id: "cardiomegaly_edema",
    label: "Cardiomegaly & Edema",
    subtitle: "Consensus: Cardiomegaly, Edema, Effusion",
    filename: "sample_cardiomegaly_edema.jpg",
    url: "/samples/sample_cardiomegaly_edema.jpg",
  },
  {
    id: "normal",
    label: "No Target Finding",
    subtitle: "Consensus: Normal Baseline",
    filename: "sample_normal.jpg",
    url: "/samples/sample_normal.jpg",
  },
];

const MAX_CLIENT_BYTES = 15 * 1024 * 1024; // 15 MB
const ALLOWED_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/jpg"]);
const ALLOWED_EXTENSIONS = /\.(png|jpe?g)$/i;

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
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [clientError, setClientError] = useState<string | null>(null);
  const [loadingPresetId, setLoadingPresetId] = useState<string | null>(null);

  const validateAndEmit = (file: File) => {
    setClientError(null);
    const validType =
      ALLOWED_MIME_TYPES.has(file.type.toLowerCase()) || ALLOWED_EXTENSIONS.test(file.name);
    if (!validType) {
      setClientError(
        `Unsupported file "${file.name}". Only PNG and JPEG chest radiographs are supported in MVP.`,
      );
      return;
    }
    if (file.size > MAX_CLIENT_BYTES) {
      const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
      setClientError(`File "${file.name}" (${sizeMb} MB) exceeds the 15 MB upload limit.`);
      return;
    }
    onFileSelected(file, null);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (isLoading) return;
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) {
      validateAndEmit(dropped);
    }
  };

  const handlePresetClick = async (preset: SamplePreset) => {
    if (isLoading || loadingPresetId) return;
    setClientError(null);
    setLoadingPresetId(preset.id);
    try {
      const res = await fetch(preset.url);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const file = new File([blob], preset.filename, { type: "image/jpeg" });
      onFileSelected(file, preset.id);
    } catch {
      setClientError(`Failed to load sample radiograph "${preset.label}".`);
    } finally {
      setLoadingPresetId(null);
    }
  };

  return (
    <div className="rounded-2xl border border-slate-800 bg-[#111827] p-4 shadow-md">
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
          "flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-5 text-center transition",
          isDragging
            ? "border-sky-400 bg-sky-950/30"
            : "border-slate-700/80 bg-slate-900/50 hover:border-sky-500/60 hover:bg-slate-900/80",
          isLoading && "cursor-wait opacity-70",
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
              validateAndEmit(file);
            }
            e.target.value = "";
          }}
        />

        <UploadCloud className="mb-2 h-7 w-7 text-sky-400" />
        <p className="text-sm font-medium text-slate-200">
          Drag &amp; drop a frontal chest X-ray, or{" "}
          <span className="text-sky-400 underline">browse file</span>
        </p>
        <p className="mt-1 text-xs text-slate-400">
          PNG or JPEG · Max 15 MB · Processed strictly in volatile memory (zero disk storage)
        </p>
        {activeFilename && (
          <div className="mt-2.5 inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/90 px-2.5 py-1 font-mono text-xs text-sky-300">
            <FileImage className="h-3.5 w-3.5" />
            Active: {activeFilename}
          </div>
        )}
      </div>

      {clientError && (
        <div
          role="alert"
          data-testid="dropzone-client-error"
          className="mt-3 flex items-center gap-2 rounded-xl border border-red-500/40 bg-red-950/50 px-3 py-2 text-xs text-red-200"
        >
          <AlertCircle className="h-4 w-4 shrink-0 text-red-400" />
          <span>{clientError}</span>
        </div>
      )}

      {/* 3 Quick-Load Sample Presets */}
      <div className="mt-3.5">
        <div className="mb-2 flex items-center gap-1.5 text-xs font-medium text-slate-400">
          <Sparkles className="h-3.5 w-3.5 text-amber-400" />
          <span>Quick-Load Radiologist-Consensus Validation Samples:</span>
        </div>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
          {SAMPLE_PRESETS.map((preset) => {
            const isSelected = activePresetId === preset.id;
            const isFetching = loadingPresetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                disabled={isLoading || Boolean(loadingPresetId)}
                data-testid={`sample-preset-${preset.id}`}
                onClick={() => void handlePresetClick(preset)}
                className={cn(
                  "flex flex-col items-start rounded-xl border px-3 py-2 text-left transition",
                  isSelected
                    ? "border-sky-500 bg-sky-950/35 text-slate-100"
                    : "border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700 hover:bg-slate-800/80",
                  (isLoading || Boolean(loadingPresetId)) && "cursor-not-allowed opacity-60",
                )}
              >
                <span className="text-xs font-semibold">
                  {isFetching ? "Loading..." : preset.label}
                </span>
                <span className="mt-0.5 text-[11px] text-slate-400">{preset.subtitle}</span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
