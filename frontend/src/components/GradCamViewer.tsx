"use client";

import { useState } from "react";
import Image from "next/image";
import { Eye, EyeOff, Grid, MapPin, Crosshair } from "lucide-react";
import { cn } from "@/lib/utils";
import type { Explainability, InputMetadata, Prediction } from "@/types/analysis";

interface GradCamViewerProps {
  inputMetadata: InputMetadata;
  explainability: Explainability;
  predictions: Prediction[];
  selectedPathology: string;
  onSelectPathology: (pathology: string) => void;
  isUpgradingAll?: boolean;
}

export function GradCamViewer({
  inputMetadata,
  explainability,
  predictions,
  selectedPathology,
  onSelectPathology,
  isUpgradingAll = false,
}: GradCamViewerProps) {
  const [opacity, setOpacity] = useState<number>(68);
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [showZoneGrid, setShowZoneGrid] = useState<boolean>(false);

  const activeHeatmap = explainability.heatmaps[selectedPathology] ?? null;

  return (
    <section
      aria-label="Interactive Radiograph and Grad-CAM++ Viewer"
      className="rounded-2xl border border-slate-800 bg-[#111827] p-4 shadow-md"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            Radiograph &amp; Grad-CAM++ Spatial Attention
          </h3>
          <p className="text-[11px] text-slate-400">
            Clinical PA/AP Orientation: <strong>Viewer-Left [R] = Patient Anatomical Right</strong>{" "}
            · Source {inputMetadata.original_dimensions[0]}×{inputMetadata.original_dimensions[1]}{" "}
            {inputMetadata.detected_format}
          </p>
        </div>
        <span className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-300">
          512×512 Aligned · {explainability.colormap}
        </span>
      </div>

      {/* 512x512 Square Radiology Lightbox */}
      <div
        data-testid="gradcam-lightbox"
        className="relative mx-auto aspect-square w-full max-w-[512px] overflow-hidden rounded-xl border border-slate-800 bg-black select-none"
      >
        <Image
          src={inputMetadata.display_preview_base64}
          alt={`Aligned chest X-ray preview (${inputMetadata.filename})`}
          width={512}
          height={512}
          unoptimized
          className="h-full w-full object-contain"
        />

        {activeHeatmap && (
          <Image
            src={activeHeatmap.heatmap_rgba_base64}
            alt={`Grad-CAM++ heatmap overlay for ${selectedPathology}`}
            width={512}
            height={512}
            unoptimized
            data-testid="gradcam-heatmap-layer"
            style={{ opacity: showOverlay ? opacity / 100 : 0 }}
            className="pointer-events-none absolute inset-0 h-full w-full object-contain transition-opacity duration-75"
          />
        )}

        {/* Optional 6+1 Anatomical Zone SVG Grid */}
        {showZoneGrid && (
          <svg
            viewBox="0 0 100 100"
            data-testid="anatomical-zone-grid"
            className="pointer-events-none absolute inset-0 h-full w-full"
          >
            {/* Right Lung Field (viewer-left 0..40) */}
            <rect
              x="0"
              y="0"
              width="40"
              height="33"
              fill="none"
              stroke="rgba(56,189,248,0.45)"
              strokeWidth="0.4"
              strokeDasharray="1.5 1.5"
            />
            <rect
              x="0"
              y="33"
              width="40"
              height="34"
              fill="none"
              stroke="rgba(56,189,248,0.45)"
              strokeWidth="0.4"
              strokeDasharray="1.5 1.5"
            />
            <rect
              x="0"
              y="67"
              width="40"
              height="33"
              fill="none"
              stroke="rgba(56,189,248,0.45)"
              strokeWidth="0.4"
              strokeDasharray="1.5 1.5"
            />
            {/* Left Lung Field (viewer-right 60..100) */}
            <rect
              x="60"
              y="0"
              width="40"
              height="33"
              fill="none"
              stroke="rgba(56,189,248,0.45)"
              strokeWidth="0.4"
              strokeDasharray="1.5 1.5"
            />
            <rect
              x="60"
              y="33"
              width="40"
              height="34"
              fill="none"
              stroke="rgba(56,189,248,0.45)"
              strokeWidth="0.4"
              strokeDasharray="1.5 1.5"
            />
            <rect
              x="60"
              y="67"
              width="40"
              height="33"
              fill="none"
              stroke="rgba(56,189,248,0.45)"
              strokeWidth="0.4"
              strokeDasharray="1.5 1.5"
            />
            {/* Central / Cardiomediastinal Zone (35..65, 30..85) */}
            <rect
              x="35"
              y="30"
              width="30"
              height="55"
              fill="none"
              stroke="rgba(251,191,36,0.55)"
              strokeWidth="0.5"
              strokeDasharray="2 1.5"
            />
            <text x="3" y="6" fill="rgba(186,230,253,0.85)" fontSize="3.2" fontFamily="monospace">
              R Upper
            </text>
            <text x="3" y="39" fill="rgba(186,230,253,0.85)" fontSize="3.2" fontFamily="monospace">
              R Mid
            </text>
            <text x="3" y="73" fill="rgba(186,230,253,0.85)" fontSize="3.2" fontFamily="monospace">
              R Lower
            </text>
            <text x="82" y="6" fill="rgba(186,230,253,0.85)" fontSize="3.2" fontFamily="monospace">
              L Upper
            </text>
            <text x="84" y="39" fill="rgba(186,230,253,0.85)" fontSize="3.2" fontFamily="monospace">
              L Mid
            </text>
            <text x="82" y="73" fill="rgba(186,230,253,0.85)" fontSize="3.2" fontFamily="monospace">
              L Lower
            </text>
            <text x="37" y="83" fill="rgba(253,230,138,0.9)" fontSize="3.0" fontFamily="monospace">
              Cardiomediastinal
            </text>
          </svg>
        )}

        {/* Radiological Orientation Markers */}
        <span
          aria-label="Patient Right Side Marker"
          className="pointer-events-none absolute top-3 left-3 rounded border border-slate-600/80 bg-slate-950/80 px-2 py-0.5 font-mono text-xs font-bold text-sky-300"
        >
          R
        </span>
        <span
          aria-label="Patient Left Side Marker"
          className="pointer-events-none absolute top-3 right-3 rounded border border-slate-600/80 bg-slate-950/80 px-2 py-0.5 font-mono text-xs font-bold text-sky-300"
        >
          L
        </span>
      </div>

      {/* Pathology Pill Switcher */}
      <div className="mt-4">
        <div className="mb-1.5 flex items-center justify-between text-xs text-slate-400">
          <span>Active Grad-CAM++ Target Pathology:</span>
          {isUpgradingAll && (
            <span className="font-mono text-[11px] text-sky-400">
              Computing requested heatmap...
            </span>
          )}
        </div>
        <div className="flex flex-wrap gap-1.5">
          {predictions.map((pred) => {
            const isSelected = pred.pathology === selectedPathology;
            const hasMap = Boolean(explainability.heatmaps[pred.pathology]);
            return (
              <button
                key={pred.pathology}
                type="button"
                data-testid={`pathology-pill-${pred.pathology}`}
                onClick={() => onSelectPathology(pred.pathology)}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition",
                  isSelected
                    ? "border-sky-400 bg-sky-500/20 text-sky-100 shadow-sm"
                    : "border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700 hover:bg-slate-800",
                )}
              >
                <span
                  className={cn(
                    "h-2 w-2 rounded-full",
                    pred.is_positive
                      ? "bg-amber-400"
                      : hasMap
                        ? "bg-sky-400"
                        : "bg-slate-600",
                  )}
                />
                <span>{pred.pathology}</span>
                <span className="font-mono text-[11px] text-slate-400">
                  {(pred.calibrated_probability * 100).toFixed(1)}%
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Opacity Slider & Overlay/Grid Toggles */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2.5 text-xs">
        <div className="flex flex-1 items-center gap-3 min-w-[200px]">
          <label htmlFor="heatmap-opacity-slider" className="whitespace-nowrap text-slate-300">
            Overlay Opacity:
          </label>
          <input
            id="heatmap-opacity-slider"
            type="range"
            min={0}
            max={100}
            value={opacity}
            disabled={!showOverlay || !activeHeatmap}
            data-testid="heatmap-opacity-slider"
            onChange={(e) => setOpacity(Number(e.target.value))}
            className="h-1.5 flex-1 cursor-pointer accent-sky-400 disabled:cursor-not-allowed disabled:opacity-50"
          />
          <span className="w-10 text-right font-mono text-slate-200">
            {showOverlay ? `${opacity}%` : "Off"}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            data-testid="toggle-overlay-btn"
            onClick={() => setShowOverlay((prev) => !prev)}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-medium transition",
              showOverlay
                ? "border-sky-500/50 bg-sky-500/15 text-sky-200"
                : "border-slate-700 bg-slate-800 text-slate-300",
            )}
          >
            {showOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            {showOverlay ? "Heatmap On" : "Original Only"}
          </button>

          <button
            type="button"
            data-testid="toggle-zone-grid-btn"
            onClick={() => setShowZoneGrid((prev) => !prev)}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-medium transition",
              showZoneGrid
                ? "border-amber-500/50 bg-amber-500/15 text-amber-200"
                : "border-slate-700 bg-slate-800 text-slate-300",
            )}
          >
            <Grid className="h-3.5 w-3.5" />
            6-Zone Grid
          </button>
        </div>
      </div>

      {/* Anatomical Zone & Peak Activation Badge */}
      <div
        data-testid="anatomical-zone-summary"
        className="mt-3 rounded-xl border border-slate-800/90 bg-slate-900/40 px-3.5 py-2.5 text-xs"
      >
        {activeHeatmap ? (
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <MapPin className="h-3.5 w-3.5 text-amber-400" />
              <span className="text-slate-400">Anatomical Focus ({selectedPathology}):</span>
              {activeHeatmap.spatial_zones.length > 0 ? (
                activeHeatmap.spatial_zones.map((zone) => (
                  <span
                    key={zone}
                    className="rounded-md border border-amber-500/30 bg-amber-500/15 px-2 py-0.5 font-medium text-amber-200"
                  >
                    {zone}
                  </span>
                ))
              ) : (
                <span className="text-slate-400">Diffuse / low activation</span>
              )}
            </div>
            <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-400">
              <Crosshair className="h-3 w-3 text-sky-400" />
              Peak ({activeHeatmap.peak_activation_coords[0]?.toFixed(2)},{" "}
              {activeHeatmap.peak_activation_coords[1]?.toFixed(2)}) · Mean{" "}
              {activeHeatmap.mean_activation.toFixed(2)}
            </span>
          </div>
        ) : (
          <p className="text-slate-400">
            No Grad-CAM++ heatmap computed for <strong>{selectedPathology}</strong> under current
            scope. Click a pathology pill or select <em>All 5 Classes</em> to generate all overlays.
          </p>
        )}
      </div>
    </section>
  );
}
