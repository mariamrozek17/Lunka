"use client";

import React, { useRef, useState } from "react";
import { validateClientXRayFile } from "@/lib/samples";
import { cn } from "@/lib/utils";
import type {
  Explainability,
  InferenceMetadata,
  InputMetadata,
  ModelUsed,
  Prediction,
} from "@/types/analysis";

interface GradCamViewerProps {
  requestId: string;
  modelUsed: ModelUsed;
  inputMetadata: InputMetadata;
  explainability: Explainability;
  inferenceMetadata: InferenceMetadata;
  predictions: Prediction[];
  selectedPathology: string;
  showOverlay: boolean;
  onToggleOverlay: () => void;
  showZoneGrid: boolean;
  onToggleZoneGrid: () => void;
  isAnalyzing?: boolean;
  onUploadError?: (msg: string | null) => void;
  onReplaceFile: (file: File) => void;
}

function ensurePngDataUri(raw: string): string {
  const trimmed = raw.trim();
  if (trimmed.startsWith("data:image/")) {
    return trimmed;
  }
  return `data:image/png;base64,${trimmed}`;
}

export function GradCamViewer({
  requestId,
  modelUsed,
  inputMetadata,
  explainability,
  inferenceMetadata,
  predictions,
  selectedPathology,
  showOverlay,
  onToggleOverlay,
  showZoneGrid,
  onToggleZoneGrid,
  isAnalyzing = false,
  onUploadError,
  onReplaceFile,
}: GradCamViewerProps) {
  const replaceInputRef = useRef<HTMLInputElement | null>(null);
  const [opacity, setOpacity] = useState<number>(68);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const activeHeatmap = explainability.heatmaps[selectedPathology] ?? null;
  const activePrediction =
    predictions.find((p) => p.pathology === selectedPathology) ?? null;

  const previewSrc = ensurePngDataUri(inputMetadata.display_preview_base64);
  const heatmapSrc = activeHeatmap
    ? ensurePngDataUri(activeHeatmap.heatmap_rgba_base64)
    : null;

  const handleFile = (file: File) => {
    const err = validateClientXRayFile(file);
    if (err) {
      onUploadError?.(err);
      return;
    }
    onUploadError?.(null);
    onReplaceFile(file);
  };

  return (
    <section
      aria-label="Radiograph and Grad-CAM++ PACS Lightbox"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragging(false);
        const dropped = e.dataTransfer.files?.[0];
        if (dropped) {
          handleFile(dropped);
        }
      }}
      className="relative flex flex-1 min-h-0 flex-col bg-black select-none"
    >
      <input
        ref={replaceInputRef}
        type="file"
        accept="image/png,image/jpeg,.png,.jpg,.jpeg"
        data-testid="replace-file-input"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) {
            handleFile(file);
          }
          e.target.value = "";
        }}
      />

      {/* Drag-over replacement feedback */}
      {isDragging && (
        <div className="pointer-events-none absolute inset-0 z-50 flex items-center justify-center border-2 border-dashed border-[#F4F4F5] bg-black/80">
          <span className="font-mono text-xs uppercase tracking-[0.14em] text-[#F4F4F5]">
            Drop Radiograph to Analyze
          </span>
        </div>
      )}

      {/* Centered #000000 Canvas + 4-Corner DICOM Monospace HUD */}
      <div className="relative flex flex-1 min-h-[340px] items-center justify-center overflow-hidden p-3 sm:p-4">
        {/* Top-Left DICOM HUD */}
        <div className="pointer-events-none absolute top-2.5 left-3.5 z-40 font-mono tabular-nums text-[10px] leading-snug text-[#A1A1AA]">
          <div className="text-[#F4F4F5]">
            {modelUsed.model_id.toUpperCase()} · V{modelUsed.version}
          </div>
          <div className="text-[#71717A]">
            {inferenceMetadata.calibration_method === "platt_scaling"
              ? "PLATT SCALING"
              : "RAW SIGMOID"}{" "}
            · {inputMetadata.original_dimensions[0]}×{inputMetadata.original_dimensions[1]}{" "}
            {inputMetadata.detected_format}
          </div>
        </div>

        {/* Top-Right DICOM HUD (Clinical Orientation Markers) */}
        <div className="pointer-events-none absolute top-2.5 right-3.5 z-40 text-right font-mono tabular-nums text-[10px] leading-snug text-[#A1A1AA]">
          <div className="text-[#F4F4F5]">[R] PATIENT RIGHT · [L] PATIENT LEFT</div>
          <div className="text-[#71717A]">
            CMAP {explainability.colormap.toUpperCase()} · 512×512 ALIGNED
          </div>
        </div>

        {/* Bottom-Left DICOM HUD (Active Target + Peak + Anatomical Zones) */}
        <div
          data-testid="anatomical-zone-summary"
          className="pointer-events-none absolute bottom-2.5 left-3.5 z-40 max-w-[60%] font-mono tabular-nums text-[10px] leading-snug"
        >
          <div
            className={
              activePrediction?.is_positive ? "text-[#F59E0B]" : "text-[#F4F4F5]"
            }
          >
            TARGET: {selectedPathology.toUpperCase()}
            {activePrediction
              ? ` · ${(activePrediction.calibrated_probability * 100).toFixed(1)}%`
              : ""}
          </div>
          {activeHeatmap ? (
            <div className="truncate text-[#A1A1AA]">
              PEAK ({activeHeatmap.peak_activation_coords[0]?.toFixed(2)},{" "}
              {activeHeatmap.peak_activation_coords[1]?.toFixed(2)}) · MEAN{" "}
              {activeHeatmap.mean_activation.toFixed(2)} ·{" "}
              {activeHeatmap.spatial_zones.length > 0
                ? activeHeatmap.spatial_zones.join(", ").toUpperCase()
                : "DIFFUSE"}
            </div>
          ) : (
            <div className="text-[#71717A]">
              NO OVERLAY COMPUTED UNDER SCOPE {inferenceMetadata.explain_classes.toUpperCase()}
            </div>
          )}
        </div>

        {/* Bottom-Right DICOM HUD (Latency & Device Telemetry) */}
        <div
          data-testid="inference-telemetry-bar"
          className="pointer-events-none absolute right-3.5 bottom-2.5 z-40 text-right font-mono tabular-nums text-[10px] leading-snug text-[#71717A]"
        >
          <div className="text-[#A1A1AA]">
            TOT {inferenceMetadata.total_latency_ms.toFixed(0)}MS · FWD{" "}
            {inferenceMetadata.forward_pass_ms.toFixed(0)}MS · CAM{" "}
            {inferenceMetadata.gradcam_ms.toFixed(0)}MS
          </div>
          <div>
            {inferenceMetadata.device.toUpperCase()} · {requestId}
          </div>
        </div>

        {/* Explicit Non-Zero 1:1 Square Lightbox Frame */}
        <div
          data-testid="gradcam-lightbox"
          className="relative aspect-square w-full max-w-[760px] lg:h-[min(78vh,760px)] lg:w-[min(78vh,760px)] lg:max-h-full lg:max-w-full overflow-hidden border border-[#1C1C20] bg-black"
        >
          {/* Base Layer: 512x512 Geometry-Aligned Grayscale Radiograph */}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={previewSrc}
            alt={`Aligned chest X-ray preview (${inputMetadata.filename})`}
            decoding="sync"
            draggable={false}
            data-testid="radiograph-preview-img"
            className="absolute inset-0 z-10 block h-full w-full object-contain"
          />

          {/* Overlay Layer: 512x512 Transparent RGBA Grad-CAM++ Activation Map */}
          {heatmapSrc && (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={heatmapSrc}
              alt={`Grad-CAM++ heatmap overlay for ${selectedPathology}`}
              decoding="sync"
              draggable={false}
              data-testid="gradcam-heatmap-layer"
              style={{ opacity: showOverlay ? opacity / 100 : 0 }}
              className="pointer-events-none absolute inset-0 z-20 block h-full w-full object-contain transition-opacity duration-75"
            />
          )}

          {/* Optional 6+1 Radiological Zone Overlay Grid */}
          {showZoneGrid && (
            <svg
              viewBox="0 0 100 100"
              data-testid="anatomical-zone-grid"
              className="pointer-events-none absolute inset-0 z-30 h-full w-full"
            >
              {/* Right Lung Field (viewer-left 0..40) */}
              <rect
                x="0"
                y="0"
                width="40"
                height="33"
                fill="none"
                stroke="rgba(244,244,245,0.35)"
                strokeWidth="0.35"
                strokeDasharray="1.5 1.5"
              />
              <rect
                x="0"
                y="33"
                width="40"
                height="34"
                fill="none"
                stroke="rgba(244,244,245,0.35)"
                strokeWidth="0.35"
                strokeDasharray="1.5 1.5"
              />
              <rect
                x="0"
                y="67"
                width="40"
                height="33"
                fill="none"
                stroke="rgba(244,244,245,0.35)"
                strokeWidth="0.35"
                strokeDasharray="1.5 1.5"
              />
              {/* Left Lung Field (viewer-right 60..100) */}
              <rect
                x="60"
                y="0"
                width="40"
                height="33"
                fill="none"
                stroke="rgba(244,244,245,0.35)"
                strokeWidth="0.35"
                strokeDasharray="1.5 1.5"
              />
              <rect
                x="60"
                y="33"
                width="40"
                height="34"
                fill="none"
                stroke="rgba(244,244,245,0.35)"
                strokeWidth="0.35"
                strokeDasharray="1.5 1.5"
              />
              <rect
                x="60"
                y="67"
                width="40"
                height="33"
                fill="none"
                stroke="rgba(244,244,245,0.35)"
                strokeWidth="0.35"
                strokeDasharray="1.5 1.5"
              />
              {/* Cardiomediastinal Silhouette (35..65, 30..85) */}
              <rect
                x="35"
                y="30"
                width="30"
                height="55"
                fill="none"
                stroke="rgba(245,158,11,0.55)"
                strokeWidth="0.45"
                strokeDasharray="2 1.5"
              />
              {[
                { x: 1.5, y: 2.2, w: 14.5, h: 4.4, tx: 2.5, ty: 5.3, label: "R UPPER", card: false },
                { x: 1.5, y: 35.2, w: 11.2, h: 4.4, tx: 2.5, ty: 38.3, label: "R MID", card: false },
                { x: 1.5, y: 69.2, w: 14.5, h: 4.4, tx: 2.5, ty: 72.3, label: "R LOWER", card: false },
                { x: 84.0, y: 2.2, w: 14.5, h: 4.4, tx: 85.0, ty: 5.3, label: "L UPPER", card: false },
                { x: 87.3, y: 35.2, w: 11.2, h: 4.4, tx: 88.3, ty: 38.3, label: "L MID", card: false },
                { x: 84.0, y: 69.2, w: 14.5, h: 4.4, tx: 85.0, ty: 72.3, label: "L LOWER", card: false },
                { x: 35.6, y: 79.8, w: 28.8, h: 4.4, tx: 36.6, ty: 82.9, label: "CARDIOMEDIASTINAL", card: true },
              ].map((item) => (
                <g key={item.label}>
                  <rect
                    x={item.x}
                    y={item.y}
                    width={item.w}
                    height={item.h}
                    rx="0.8"
                    fill="rgba(0,0,0,0.68)"
                    stroke={item.card ? "rgba(245,158,11,0.45)" : "rgba(244,244,245,0.22)"}
                    strokeWidth="0.25"
                  />
                  <text
                    x={item.tx}
                    y={item.ty}
                    fill={item.card ? "rgba(245,158,11,0.95)" : "rgba(244,244,245,0.92)"}
                    fontSize={item.card ? "2.65" : "2.8"}
                    fontFamily="monospace"
                  >
                    {item.label}
                  </text>
                </g>
              ))}
            </svg>
          )}
        </div>
      </div>

      {/* Minimal Bottom Dock */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#222225] bg-[#111113]/90 px-4 py-2 backdrop-blur-sm">
        <div className="flex items-center gap-3">
          <label
            htmlFor="heatmap-opacity-slider"
            className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#A1A1AA]"
          >
            Opacity
          </label>
          <input
            id="heatmap-opacity-slider"
            type="range"
            min={0}
            max={100}
            value={opacity}
            disabled={!showOverlay || !heatmapSrc}
            data-testid="heatmap-opacity-slider"
            onChange={(e) => setOpacity(Number(e.target.value))}
            style={{
              background:
                showOverlay && heatmapSrc
                  ? `linear-gradient(to right, #f59e0b 0%, #f59e0b ${opacity}%, #27272a ${opacity}%, #27272a 100%)`
                  : "#27272a",
            }}
            className="pacs-slider w-28 cursor-pointer disabled:cursor-not-allowed disabled:opacity-40 sm:w-40"
          />
          <span className="w-10 text-right font-mono tabular-nums text-[11px] text-[#F4F4F5]">
            {showOverlay ? `${opacity}%` : "OFF"}
          </span>
        </div>

        <div
          role="group"
          aria-label="Lightbox Controls"
          className="inline-flex flex-wrap items-center divide-x divide-[#222225] border border-[#222225] bg-[#09090B]"
        >
          <button
            type="button"
            data-testid="toggle-overlay-btn"
            onClick={onToggleOverlay}
            className={cn(
              "px-2.5 py-1 font-mono text-[10px] uppercase tracking-[0.08em] transition",
              showOverlay
                ? "bg-[#1F1F24] text-[#F4F4F5]"
                : "text-[#71717A] hover:bg-[#111113] hover:text-[#A1A1AA]",
            )}
          >
            Heatmap [H]
          </button>

          <button
            type="button"
            data-testid="toggle-zone-grid-btn"
            onClick={onToggleZoneGrid}
            className={cn(
              "px-2.5 py-1 font-mono text-[10px] uppercase tracking-[0.08em] transition",
              showZoneGrid
                ? "bg-amber-500/10 text-[#F59E0B]"
                : "text-[#71717A] hover:bg-[#111113] hover:text-[#A1A1AA]",
            )}
          >
            6-Zone Grid [G]
          </button>

          <button
            type="button"
            disabled={isAnalyzing}
            data-testid="replace-image-btn"
            onClick={() => replaceInputRef.current?.click()}
            className="px-2.5 py-1 font-mono text-[10px] uppercase tracking-[0.08em] text-[#A1A1AA] transition hover:bg-[#111113] hover:text-[#F4F4F5] disabled:opacity-45"
          >
            Replace Image
          </button>
        </div>
      </div>
    </section>
  );
}
