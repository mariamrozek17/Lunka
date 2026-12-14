"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2, RefreshCw } from "lucide-react";
import { DescriptionPanel } from "@/components/DescriptionPanel";
import { useDisclaimer } from "@/components/DisclaimerContext";
import { FindingsMatrix } from "@/components/FindingsMatrix";
import { GradCamViewer } from "@/components/GradCamViewer";
import { ModelSelector } from "@/components/ModelSelector";
import { OodWarningAlert } from "@/components/OodWarningAlert";
import { XRayDropzone } from "@/components/XRayDropzone";
import { useLanguage } from "@/context/LanguageContext";
import {
  MODEL_OPERATING_THRESHOLDS,
  PRESET_COPY,
  TARGET_PATHOLOGY_KEYS,
  localizePathology,
} from "@/lib/i18n";
import {
  API_BASE_URL,
  ApiClientError,
  analyzeXRay,
  fetchHealth,
  fetchModels,
} from "@/lib/api";
import {
  SAMPLE_PRESETS,
  fetchSamplePresetFile,
  validateClientXRayFile,
} from "@/lib/samples";
import { cn } from "@/lib/utils";
import type {
  AnalyzeResponse,
  Disclaimer,
  ExplainClassesMode,
  HeatmapColormap,
  ModelInfo,
  SamplePreset,
} from "@/types/analysis";

const DEFAULT_MODEL_ID = "swin_tiny_chexpert";

interface ApiErrorDisplay {
  code: string;
  message: string;
  requestId?: string;
}

export function RadiologyWorkspace() {
  const { setDisclaimer } = useDisclaimer();
  const { locale, t } = useLanguage();

  // Backend metadata state
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [isBootstrapping, setIsBootstrapping] = useState<boolean>(true);
  const [backendOfflineError, setBackendOfflineError] = useState<string | null>(null);

  // User selection & XAI configuration state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>(DEFAULT_MODEL_ID);
  const [explainClasses, setExplainClasses] = useState<ExplainClassesMode>("positive_or_top1");
  const [colormap, setColormap] = useState<HeatmapColormap>("inferno");

  // Viewer overlay controls (shared with keyboard shortcuts)
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [showZoneGrid, setShowZoneGrid] = useState<boolean>(false);

  // Active analysis & pathology inspection state
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [selectedPathology, setSelectedPathology] = useState<string>("Pleural Effusion");
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [isUpgradingAll, setIsUpgradingAll] = useState<boolean>(false);
  const [loadingPresetId, setLoadingPresetId] = useState<string | null>(null);
  const [inspectorUploadError, setInspectorUploadError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<ApiErrorDisplay | null>(null);

  const inspectorInputRef = useRef<HTMLInputElement | null>(null);
  const analyzeAbortRef = useRef<AbortController | null>(null);
  const analyzeSeqRef = useRef<number>(0);

  const applyBackendMetadata = useCallback(
    (modelsRes: { models: ModelInfo[]; disclaimer: Disclaimer }) => {
      setModels(modelsRes.models);
      setDisclaimer(modelsRes.disclaimer);
      setBackendOfflineError(null);

      setSelectedModelId((prev) => {
        const prevValid = modelsRes.models.some((m) => m.model_id === prev && m.is_loaded);
        if (prevValid) return prev;
        const preferred = modelsRes.models.find(
          (m) => m.model_id === DEFAULT_MODEL_ID && m.is_loaded,
        );
        if (preferred) return preferred.model_id;
        return (
          modelsRes.models.find((m) => m.is_loaded)?.model_id ??
          modelsRes.models[0]?.model_id ??
          DEFAULT_MODEL_ID
        );
      });
    },
    [setDisclaimer],
  );

  const applyBackendError = useCallback(
    (err: unknown) => {
      if (err instanceof DOMException && err.name === "AbortError") return;
      if (err instanceof Error && err.name === "AbortError") return;
      if (err instanceof ApiClientError && err.disclaimer) {
        setDisclaimer(err.disclaimer);
      }
      const detail =
        err instanceof Error ? err.message : "Connection refused by inference backend.";
      setBackendOfflineError(
        `Unable to reach FastAPI service at ${API_BASE_URL} (${detail}).`,
      );
    },
    [setDisclaimer],
  );

  const bootstrapAbortRef = useRef<AbortController | null>(null);

  const executeBootstrap = useCallback(
    (controller: AbortController) => {
      Promise.all([fetchHealth(controller.signal), fetchModels(controller.signal)])
        .then(([, modelsRes]) => {
          if (controller.signal.aborted) return;
          applyBackendMetadata(modelsRes);
        })
        .catch((err: unknown) => {
          if (controller.signal.aborted) return;
          applyBackendError(err);
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setIsBootstrapping(false);
          }
        });
    },
    [applyBackendError, applyBackendMetadata],
  );

  useEffect(() => {
    const controller = new AbortController();
    bootstrapAbortRef.current = controller;
    executeBootstrap(controller);

    return () => {
      controller.abort();
      analyzeAbortRef.current?.abort();
    };
  }, [executeBootstrap]);

  const handleRetryBackend = () => {
    bootstrapAbortRef.current?.abort();
    const controller = new AbortController();
    bootstrapAbortRef.current = controller;
    setIsBootstrapping(true);
    setBackendOfflineError(null);
    executeBootstrap(controller);
  };

  const executeAnalysis = useCallback(
    async (params: {
      file: File;
      modelId: string;
      explainMode: ExplainClassesMode;
      cmap: HeatmapColormap;
      preservePathology: string | null;
      upgradingAll: boolean;
    }) => {
      analyzeAbortRef.current?.abort();
      const controller = new AbortController();
      analyzeAbortRef.current = controller;
      const seq = ++analyzeSeqRef.current;

      setIsAnalyzing(true);
      setIsUpgradingAll(params.upgradingAll);
      setApiError(null);
      setInspectorUploadError(null);

      try {
        const resp = await analyzeXRay({
          file: params.file,
          modelId: params.modelId,
          explainClasses: params.explainMode,
          colormap: params.cmap,
          signal: controller.signal,
        });

        if (seq !== analyzeSeqRef.current || controller.signal.aborted) {
          return;
        }

        setAnalysis(resp);
        setDisclaimer(resp.disclaimer);

        const topPathology = resp.predictions[0]?.pathology ?? "Pleural Effusion";
        const requested = params.preservePathology;
        const hasRequestedInPredictions =
          requested !== null && resp.predictions.some((p) => p.pathology === requested);

        if (params.upgradingAll && hasRequestedInPredictions && requested) {
          setSelectedPathology(requested);
        } else if (
          hasRequestedInPredictions &&
          requested &&
          (params.explainMode === "none" || Boolean(resp.explainability.heatmaps[requested]))
        ) {
          setSelectedPathology(requested);
        } else {
          setSelectedPathology(topPathology);
        }
      } catch (err) {
        if (seq !== analyzeSeqRef.current || controller.signal.aborted) {
          return;
        }
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        if (err instanceof Error && err.name === "AbortError") {
          return;
        }

        if (err instanceof ApiClientError) {
          if (err.disclaimer) {
            setDisclaimer(err.disclaimer);
          }
          setApiError({
            code: err.code,
            message: err.message,
            requestId: err.requestId,
          });
        } else {
          setApiError({
            code: "NETWORK_UNREACHABLE",
            message:
              err instanceof Error
                ? err.message
                : `Failed to connect to ${API_BASE_URL}/api/v1/analyze.`,
          });
        }
      } finally {
        if (seq === analyzeSeqRef.current) {
          setIsAnalyzing(false);
          setIsUpgradingAll(false);
        }
      }
    },
    [setDisclaimer],
  );

  const handleFileSelected = useCallback(
    (file: File, presetId: string | null) => {
      setSelectedFile(file);
      setActivePresetId(presetId);
      void executeAnalysis({
        file,
        modelId: selectedModelId,
        explainMode: explainClasses,
        cmap: colormap,
        preservePathology: null,
        upgradingAll: false,
      });
    },
    [colormap, executeAnalysis, explainClasses, selectedModelId],
  );

  const handleSelectModel = (nextModelId: string) => {
    if (nextModelId === selectedModelId) return;
    setSelectedModelId(nextModelId);
    if (selectedFile) {
      void executeAnalysis({
        file: selectedFile,
        modelId: nextModelId,
        explainMode: explainClasses,
        cmap: colormap,
        preservePathology: selectedPathology,
        upgradingAll: false,
      });
    }
  };

  const handleExplainClassesChange = (nextMode: ExplainClassesMode) => {
    if (nextMode === explainClasses) return;
    setExplainClasses(nextMode);
    if (selectedFile) {
      void executeAnalysis({
        file: selectedFile,
        modelId: selectedModelId,
        explainMode: nextMode,
        cmap: colormap,
        preservePathology: selectedPathology,
        upgradingAll: false,
      });
    }
  };

  const handleColormapChange = (nextColormap: HeatmapColormap) => {
    if (nextColormap === colormap) return;
    setColormap(nextColormap);
    if (selectedFile) {
      void executeAnalysis({
        file: selectedFile,
        modelId: selectedModelId,
        explainMode: explainClasses,
        cmap: nextColormap,
        preservePathology: selectedPathology,
        upgradingAll: false,
      });
    }
  };

  const handleSelectPathology = useCallback(
    (pathology: string) => {
      setSelectedPathology(pathology);
      if (
        analysis &&
        !analysis.explainability.heatmaps[pathology] &&
        explainClasses === "positive_or_top1" &&
        selectedFile
      ) {
        setExplainClasses("all");
        void executeAnalysis({
          file: selectedFile,
          modelId: selectedModelId,
          explainMode: "all",
          cmap: colormap,
          preservePathology: pathology,
          upgradingAll: true,
        });
      }
    },
    [analysis, colormap, executeAnalysis, explainClasses, selectedFile, selectedModelId],
  );

  const handleInspectorPreset = async (preset: SamplePreset) => {
    if (isAnalyzing || loadingPresetId) return;
    setInspectorUploadError(null);
    setLoadingPresetId(preset.id);
    const localizedLabel = PRESET_COPY[preset.id]?.[locale]?.label ?? preset.label;
    try {
      const file = await fetchSamplePresetFile(preset);
      handleFileSelected(file, preset.id);
    } catch {
      setInspectorUploadError(t.presetFetchError(localizedLabel));
    } finally {
      setLoadingPresetId(null);
    }
  };

  const handleInspectorUpload = (file: File) => {
    const err = validateClientXRayFile(file, locale);
    if (err) {
      setInspectorUploadError(err);
      return;
    }
    setInspectorUploadError(null);
    handleFileSelected(file, null);
  };

  const handleRetryAnalysis = () => {
    if (!selectedFile) return;
    void executeAnalysis({
      file: selectedFile,
      modelId: selectedModelId,
      explainMode: explainClasses,
      cmap: colormap,
      preservePathology: selectedPathology,
      upgradingAll: false,
    });
  };

  // Keyboard shortcuts: H (heatmap), G (zone grid), 1-5 (select pathology row)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (document.querySelector('[role="dialog"]')) return;

      const target = e.target as HTMLElement | null;
      if (target) {
        const tag = target.tagName;
        if (tag === "SELECT" || tag === "TEXTAREA") return;
        if (tag === "INPUT" && (target as HTMLInputElement).type !== "range") return;
        if (target.isContentEditable) return;
      }

      if (!analysis) return;

      const key = e.key.toLowerCase();
      if (key === "h") {
        e.preventDefault();
        setShowOverlay((prev) => !prev);
      } else if (key === "g") {
        e.preventDefault();
        setShowZoneGrid((prev) => !prev);
      } else if (key >= "1" && key <= "5") {
        const idx = Number(key) - 1;
        const pred = analysis.predictions[idx];
        if (pred) {
          e.preventDefault();
          handleSelectPathology(pred.pathology);
        }
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [analysis, handleSelectPathology]);

  const activeStandbyModel = models.find((m) => m.model_id === selectedModelId) ?? null;
  const standbyThresholds =
    MODEL_OPERATING_THRESHOLDS[selectedModelId] ?? MODEL_OPERATING_THRESHOLDS.swin_tiny_chexpert;
  const standbyIsRaw = activeStandbyModel?.calibration_method === "none_raw_sigmoid";
  const standbyCalLabel = standbyIsRaw ? t.calShortRaw : t.calShortPlatt;
  const standbyThrLabel =
    activeStandbyModel?.threshold_strategy === "xrv_native_op_threshs"
      ? t.thrShortXrv
      : t.thrShortYouden;

  return (
    <div className="flex flex-1 min-h-0 flex-col bg-[#09090B]">
      {/* 1. Ultra-Slim Top Workstation Chrome (~44px) */}
      <ModelSelector
        models={models}
        selectedModelId={selectedModelId}
        onSelectModel={handleSelectModel}
        explainClasses={explainClasses}
        onExplainClassesChange={handleExplainClassesChange}
        colormap={colormap}
        onColormapChange={handleColormapChange}
      />

      {/* Non-Blocking Cold-Start Loading Strip */}
      {isBootstrapping && models.length === 0 && !backendOfflineError && (
        <div
          role="status"
          data-testid="backend-loading-banner"
          className="flex items-center gap-2 border-b border-[#222225] bg-[#111113] px-4 py-1.5 font-mono text-[11px] text-[#A1A1AA]"
        >
          <Loader2 className="h-3 w-3 animate-spin text-[#F59E0B]" />
          <span>{t.backendLoading}</span>
        </div>
      )}

      {/* Offline Backend Error Strip */}
      {backendOfflineError && (
        <div
          role="alert"
          data-testid="backend-offline-banner"
          className="flex flex-wrap items-center justify-between gap-2 border-b border-[#EF4444]/35 bg-[#1A0D0E] px-4 py-1.5 text-[11px] text-red-200"
        >
          <span className="font-mono">{backendOfflineError}</span>
          <button
            type="button"
            data-testid="retry-backend-btn"
            disabled={isBootstrapping}
            onClick={handleRetryBackend}
            className="inline-flex items-center gap-1.5 rounded border border-red-400/40 bg-red-950/70 px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-[0.08em] text-red-100 hover:bg-red-900/70 disabled:opacity-50"
          >
            <RefreshCw className={cn("h-3 w-3", isBootstrapping && "animate-spin")} />
            {t.retryBtn}
          </button>
        </div>
      )}

      {/* Main Split Workstation (Locked Viewport on Desktop, Stacked on Mobile) */}
      <main className="flex flex-1 min-h-0 flex-col lg:flex-row">
        {/* Left Main Lightbox (~62% width, pure #000000) */}
        <div className="relative flex flex-1 min-h-0 flex-col bg-black lg:min-w-0">
          {analysis ? (
            <GradCamViewer
              modelUsed={analysis.model_used}
              inputMetadata={analysis.input_metadata}
              explainability={analysis.explainability}
              inferenceMetadata={analysis.inference_metadata}
              selectedPathology={selectedPathology}
              showOverlay={showOverlay}
              onToggleOverlay={() => setShowOverlay((prev) => !prev)}
              showZoneGrid={showZoneGrid}
              onToggleZoneGrid={() => setShowZoneGrid((prev) => !prev)}
              isAnalyzing={isAnalyzing}
              onUploadError={setInspectorUploadError}
              onReplaceFile={(file) => handleFileSelected(file, null)}
            />
          ) : isAnalyzing ? (
            <div
              data-testid="viewer-loading-skeleton"
              className="flex flex-1 min-h-[380px] flex-col items-center justify-center bg-black p-8 text-center"
            >
              <Loader2 className="mb-3 h-6 w-6 animate-spin text-[#F4F4F5]" />
              <p className="font-mono text-xs uppercase tracking-[0.12em] text-[#F4F4F5]">
                {t.runningHeadline}
              </p>
              <p className="mt-1 font-mono text-[11px] text-[#71717A]">{t.runningSub}</p>
            </div>
          ) : (
            <XRayDropzone
              activeFilename={selectedFile?.name ?? null}
              activePresetId={activePresetId}
              isLoading={isAnalyzing}
              onFileSelected={handleFileSelected}
            />
          )}
        </div>

        {/* Right Clinical Inspector Sidebar (~38% / 420-460px, independently scrollable) */}
        <aside
          aria-label="Clinical Findings Inspector"
          className="pacs-scroll flex w-full shrink-0 flex-col border-t border-[#222225] bg-[#09090B] lg:w-[430px] xl:w-[460px] lg:border-t-0 lg:border-l lg:overflow-y-auto"
        >
          {/* Compact Top Preset / Upload Strip when radiograph is loaded */}
          {analysis && (
            <div className="border-b border-[#222225] bg-[#111113] px-4 py-2.5">
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <span className="shrink-0 font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[#71717A]">
                  {t.studyInputLabel}
                </span>
                <span className="min-w-0 truncate font-mono text-[10px] text-[#A1A1AA]">
                  {selectedFile?.name ?? analysis.input_metadata.filename}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {SAMPLE_PRESETS.map((preset) => {
                  const isActive = activePresetId === preset.id;
                  const isFetching = loadingPresetId === preset.id;
                  const localizedPreset = PRESET_COPY[preset.id]?.[locale];
                  const compactLabel = localizedPreset?.compactLabel ?? preset.label;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      title={localizedPreset?.subtitle ?? preset.subtitle}
                      disabled={isAnalyzing || Boolean(loadingPresetId)}
                      data-testid={`sample-preset-${preset.id}`}
                      onClick={() => void handleInspectorPreset(preset)}
                      className={cn(
                        "flex-1 whitespace-nowrap rounded border px-2 py-1 font-mono text-[10px] transition",
                        isActive
                          ? "border-[#F4F4F5] bg-[#1F1F24] text-[#F4F4F5]"
                          : "border-[#222225] bg-[#09090B] text-[#A1A1AA] hover:border-[#3F3F46] hover:text-[#F4F4F5]",
                        (isAnalyzing || Boolean(loadingPresetId)) && "cursor-not-allowed opacity-50",
                      )}
                    >
                      {isFetching ? "..." : compactLabel}
                    </button>
                  );
                })}
                <input
                  ref={inspectorInputRef}
                  type="file"
                  accept="image/png,image/jpeg,.png,.jpg,.jpeg"
                  data-testid="xray-file-input"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) {
                      handleInspectorUpload(file);
                    }
                    e.target.value = "";
                  }}
                />
                <button
                  type="button"
                  disabled={isAnalyzing}
                  data-testid="inspector-upload-btn"
                  onClick={() => inspectorInputRef.current?.click()}
                  className="shrink-0 rounded border border-[#27272A] bg-[#18181B] px-2.5 py-1 font-mono text-[10px] uppercase tracking-[0.08em] text-[#F4F4F5] transition hover:border-[#52525B] disabled:opacity-50"
                >
                  {t.uploadBtn}
                </button>
              </div>
              {inspectorUploadError && (
                <p
                  role="alert"
                  className="mt-1.5 font-mono text-[10px] text-[#EF4444]"
                >
                  {inspectorUploadError}
                </p>
              )}
            </div>
          )}

          {/* Structured Analyze API Error Strip */}
          {apiError && (
            <div
              role="alert"
              data-testid="analyze-api-error"
              className="flex flex-wrap items-center justify-between gap-2 border-b border-[#EF4444]/40 bg-[#1A0D0E] px-4 py-2.5 text-[11px] text-red-200"
            >
              <div>
                <span className="mr-2 border border-[#EF4444]/40 bg-red-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#EF4444]">
                  {apiError.code}
                </span>
                <span>{apiError.message}</span>
                {apiError.requestId && (
                  <p className="mt-0.5 font-mono text-[10px] text-red-300/75">
                    REQ {apiError.requestId}
                  </p>
                )}
              </div>
              {selectedFile && (
                <button
                  type="button"
                  data-testid="retry-analyze-btn"
                  onClick={handleRetryAnalysis}
                  className="rounded border border-red-400/40 bg-red-950/70 px-2.5 py-1 font-mono text-[10px] uppercase tracking-[0.08em] text-red-100 hover:bg-red-900/70"
                >
                  {t.retryBtn}
                </button>
              )}
            </div>
          )}

          {analysis ? (
            <>
              <OodWarningAlert warnings={analysis.quality_warnings} />

              <FindingsMatrix
                predictions={analysis.predictions}
                calibrationMethod={analysis.inference_metadata.calibration_method}
                thresholdStrategy={analysis.inference_metadata.threshold_strategy}
                selectedPathology={selectedPathology}
                onSelectPathology={handleSelectPathology}
                isUpgradingAll={isUpgradingAll}
              />

              <DescriptionPanel
                modelUsed={analysis.model_used}
                predictions={analysis.predictions}
                heatmaps={analysis.explainability.heatmaps}
                calibrationMethod={analysis.inference_metadata.calibration_method}
              />
            </>
          ) : isAnalyzing ? (
            <div className="divide-y divide-[#222225]">
              <div className="px-4 py-6 font-mono text-[11px] text-[#71717A]">
                {t.runningHeadline.toUpperCase()}...
              </div>
              <div className="space-y-3 p-4">
                <div className="h-6 animate-pulse bg-[#111113]" />
                <div className="h-6 animate-pulse bg-[#111113]" />
                <div className="h-6 animate-pulse bg-[#111113]" />
                <div className="h-6 animate-pulse bg-[#111113]" />
                <div className="h-6 animate-pulse bg-[#111113]" />
              </div>
            </div>
          ) : (
            <div className="flex flex-1 flex-col">
              <section
                aria-label={t.scopeHeading}
                data-testid="standby-pathology-list"
                className="border-b border-[#222225]"
              >
                <div className="flex items-center justify-between gap-2 border-b border-[#222225] bg-[#111113]/50 px-4 py-2">
                  <span className="font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[#A1A1AA]">
                    {t.scopeHeading}
                  </span>
                  <span className="font-mono text-[10px] uppercase tracking-[0.08em] text-[#71717A]">
                    {standbyCalLabel} · {standbyThrLabel}
                  </span>
                </div>

                <div className="divide-y divide-[#1C1C1F]">
                  {TARGET_PATHOLOGY_KEYS.map((pathology, idx) => {
                    const thr = standbyThresholds[pathology] ?? 0.5;
                    const thrPct = (thr * 100).toFixed(1);
                    return (
                      <div
                        key={pathology}
                        className="flex items-center justify-between gap-2 border-l-2 border-l-transparent px-4 py-2.5"
                      >
                        <div className="flex min-w-0 items-center gap-2">
                          <span className="font-mono tabular-nums text-[10px] text-[#71717A]">
                            [{idx + 1}]
                          </span>
                          <span className="truncate text-xs text-[#A1A1AA]">
                            {localizePathology(pathology, locale)}
                          </span>
                        </div>
                        <div className="shrink-0 font-mono tabular-nums text-right">
                          <span className="text-xs text-[#52525B]">—</span>
                          <span className="ml-2 text-[10px] text-[#71717A]">
                            {t.thresholdPrefix} {thrPct}%
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>

              <div className="border-b border-[#222225] px-4 py-3 font-mono text-[10px] leading-relaxed text-[#71717A]">
                <p className="mb-1.5 font-semibold uppercase tracking-[0.12em] text-[#A1A1AA]">
                  {t.shortcutsHeading}
                </p>
                <div className="flex flex-col gap-1">
                  <span>{t.shortcutH}</span>
                  <span>{t.shortcutG}</span>
                  <span>{t.shortcutDigits}</span>
                </div>
              </div>

              <div className="mt-auto border-t border-[#222225] px-4 py-2.5 font-mono text-[10px] text-[#71717A]">
                {t.ramPrivacyFooter}
              </div>
            </div>
          )}
        </aside>
      </main>
    </div>
  );
}
