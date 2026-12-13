"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertOctagon,
  Loader2,
  RefreshCw,
  ScanLine,
  Stethoscope,
} from "lucide-react";
import { ConfidenceChart } from "@/components/ConfidenceChart";
import { DescriptionPanel } from "@/components/DescriptionPanel";
import { useDisclaimer } from "@/components/DisclaimerContext";
import { DisclaimerConsentModal } from "@/components/DisclaimerConsentModal";
import { GradCamViewer } from "@/components/GradCamViewer";
import { InferenceTelemetryBar } from "@/components/InferenceTelemetryBar";
import { ModelSelector } from "@/components/ModelSelector";
import { OodWarningAlert } from "@/components/OodWarningAlert";
import { XRayDropzone } from "@/components/XRayDropzone";
import {
  API_BASE_URL,
  ApiClientError,
  analyzeXRay,
  fetchHealth,
  fetchModels,
} from "@/lib/api";
import type {
  AnalyzeResponse,
  ExplainClassesMode,
  HealthResponse,
  HeatmapColormap,
  ModelInfo,
} from "@/types/analysis";

const DEFAULT_MODEL_ID = "swin_tiny_chexpert";

interface ApiErrorDisplay {
  code: string;
  message: string;
  requestId?: string;
}

export function RadiologyWorkspace() {
  const { disclaimer, setDisclaimer } = useDisclaimer();

  // Backend metadata state
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [isBootstrapping, setIsBootstrapping] = useState<boolean>(true);
  const [backendOfflineError, setBackendOfflineError] = useState<string | null>(null);

  // User selection & XAI configuration state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>(DEFAULT_MODEL_ID);
  const [explainClasses, setExplainClasses] = useState<ExplainClassesMode>("positive_or_top1");
  const [colormap, setColormap] = useState<HeatmapColormap>("inferno");

  // Active analysis & pathology inspection state
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [selectedPathology, setSelectedPathology] = useState<string>("Pleural Effusion");
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [isUpgradingAll, setIsUpgradingAll] = useState<boolean>(false);
  const [apiError, setApiError] = useState<ApiErrorDisplay | null>(null);

  // Concurrency & cancellation tracking for rapid model/colormap switches
  const analyzeAbortRef = useRef<AbortController | null>(null);
  const analyzeSeqRef = useRef<number>(0);

  const applyBackendMetadata = useCallback(
    (healthRes: HealthResponse, modelsRes: { models: ModelInfo[]; disclaimer: typeof disclaimer }) => {
      setHealth(healthRes);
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
        `Unable to reach FastAPI inference service at ${API_BASE_URL} (${detail}). Ensure uvicorn is running and retry.`,
      );
    },
    [setDisclaimer],
  );

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([fetchHealth(controller.signal), fetchModels(controller.signal)])
      .then(([healthRes, modelsRes]) => {
        if (controller.signal.aborted) return;
        applyBackendMetadata(healthRes, modelsRes);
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

    return () => {
      controller.abort();
      analyzeAbortRef.current?.abort();
    };
  }, [applyBackendError, applyBackendMetadata]);

  const handleRetryBackend = () => {
    setIsBootstrapping(true);
    setBackendOfflineError(null);
    Promise.all([fetchHealth(), fetchModels()])
      .then(([healthRes, modelsRes]) => {
        applyBackendMetadata(healthRes, modelsRes);
      })
      .catch((err: unknown) => {
        applyBackendError(err);
      })
      .finally(() => {
        setIsBootstrapping(false);
      });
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

  const handleFileSelected = (file: File, presetId: string | null) => {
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
  };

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

  const handleSelectPathology = (pathology: string) => {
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

  const activeModelDisplayName =
    analysis?.model_used.display_name ??
    models.find((m) => m.model_id === selectedModelId)?.display_name ??
    selectedModelId;

  return (
    <main className="mx-auto flex w-full max-w-7xl flex-1 flex-col gap-4 px-4 py-5 sm:px-6">
      <DisclaimerConsentModal />

      {/* Workspace Header */}
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-sky-500/30 bg-sky-500/10 text-sky-400">
            <Stethoscope className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-slate-100 sm:text-xl">
              Lunka — Chest X-Ray Neural Network Analysis Workspace
            </h1>
            <p className="text-xs text-slate-400">
              Multi-label CheXpert pathology classification, post-hoc Platt probability calibration,
              and 512×512 Grad-CAM++ spatial explainability
            </p>
          </div>
        </div>

        {isAnalyzing && (
          <div
            role="status"
            data-testid="analyzing-status-pill"
            className="inline-flex items-center gap-2 rounded-full border border-sky-500/40 bg-sky-950/70 px-3.5 py-1.5 text-xs font-medium text-sky-200"
          >
            <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-400" />
            <span>
              {isUpgradingAll
                ? "Generating all 5 Grad-CAM++ overlays..."
                : `Running ${activeModelDisplayName}...`}
            </span>
          </div>
        )}
      </header>

      {/* Backend Connectivity Alert */}
      {backendOfflineError && (
        <div
          role="alert"
          data-testid="backend-offline-banner"
          className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-red-500/40 bg-red-950/50 px-4 py-3 text-xs text-red-200"
        >
          <div className="flex items-start gap-2.5">
            <AlertOctagon className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
            <div>
              <p className="font-semibold text-red-100">Backend Service Unreachable</p>
              <p className="mt-0.5 text-red-200/90">{backendOfflineError}</p>
            </div>
          </div>
          <button
            type="button"
            data-testid="retry-backend-btn"
            disabled={isBootstrapping}
            onClick={handleRetryBackend}
            className="inline-flex items-center gap-1.5 rounded-xl border border-red-400/40 bg-red-900/60 px-3 py-1.5 text-xs font-semibold text-red-100 transition hover:bg-red-800/70 disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isBootstrapping ? "animate-spin" : ""}`} />
            Retry Connection
          </button>
        </div>
      )}

      {/* Top Model & Grad-CAM++ Control Bar */}
      <ModelSelector
        models={models}
        selectedModelId={selectedModelId}
        onSelectModel={handleSelectModel}
        explainClasses={explainClasses}
        onExplainClassesChange={handleExplainClassesChange}
        colormap={colormap}
        onColormapChange={handleColormapChange}
        health={health}
        disabled={isBootstrapping && models.length === 0}
      />

      {/* Structured API Error Banner */}
      {apiError && (
        <div
          role="alert"
          data-testid="analyze-api-error"
          className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-red-500/40 bg-red-950/55 px-4 py-3 text-xs text-red-100"
        >
          <div className="flex items-start gap-2.5">
            <AlertOctagon className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded bg-red-500/25 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-red-200">
                  {apiError.code}
                </span>
                <span className="font-medium">{apiError.message}</span>
              </div>
              {apiError.requestId && (
                <p className="mt-1 font-mono text-[11px] text-red-300/80">
                  Request ID: {apiError.requestId}
                </p>
              )}
            </div>
          </div>

          {selectedFile && (
            <button
              type="button"
              data-testid="retry-analyze-btn"
              onClick={handleRetryAnalysis}
              className="inline-flex items-center gap-1.5 rounded-xl border border-red-400/40 bg-red-900/60 px-3 py-1.5 text-xs font-semibold text-red-100 transition hover:bg-red-800/70"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry Analysis
            </button>
          )}
        </div>
      )}

      {/* Main 2-Column Clinical Radiology Grid */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12 lg:items-start">
        {/* Left Column: Image Input + 512x512 Radiograph & Grad-CAM++ Lightbox */}
        <div className="flex flex-col gap-4 lg:col-span-6">
          <XRayDropzone
            activeFilename={selectedFile?.name ?? null}
            activePresetId={activePresetId}
            isLoading={isAnalyzing}
            onFileSelected={handleFileSelected}
          />

          {analysis ? (
            <GradCamViewer
              inputMetadata={analysis.input_metadata}
              explainability={analysis.explainability}
              predictions={analysis.predictions}
              selectedPathology={selectedPathology}
              onSelectPathology={handleSelectPathology}
              isUpgradingAll={isUpgradingAll}
            />
          ) : isAnalyzing ? (
            <div
              data-testid="viewer-loading-skeleton"
              className="flex aspect-square w-full flex-col items-center justify-center rounded-2xl border border-slate-800 bg-[#111827] p-8 text-center shadow-md"
            >
              <Loader2 className="mb-3 h-8 w-8 animate-spin text-sky-400" />
              <p className="text-sm font-semibold text-slate-200">
                Running Neural Network Inference &amp; Grad-CAM++
              </p>
              <p className="mt-1 max-w-sm text-xs text-slate-400">
                Computing calibrated multi-label probabilities and 512×512 spatial activation
                overlays in volatile memory...
              </p>
            </div>
          ) : (
            <div
              data-testid="workspace-empty-state"
              className="flex min-h-[340px] flex-col items-center justify-center rounded-2xl border border-slate-800/90 bg-[#111827]/70 p-8 text-center"
            >
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-slate-700 bg-slate-900 text-sky-400">
                <ScanLine className="h-6 w-6" />
              </div>
              <h2 className="text-sm font-semibold text-slate-200">
                No Chest Radiograph Loaded
              </h2>
              <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-400">
                Upload a frontal PNG/JPEG chest X-ray above or select one of the three
                radiologist-consensus validation presets to inspect calibrated predictions,
                operating thresholds, Grad-CAM++ spatial heatmaps, and the structured XAI summary.
              </p>
            </div>
          )}
        </div>

        {/* Right Column: OOD Warnings, Calibrated Confidence Bars & Deterministic Report */}
        <div className="flex flex-col gap-4 lg:col-span-6">
          {analysis ? (
            <>
              <OodWarningAlert warnings={analysis.quality_warnings} />

              <ConfidenceChart
                predictions={analysis.predictions}
                calibrationMethod={analysis.inference_metadata.calibration_method}
                thresholdStrategy={analysis.inference_metadata.threshold_strategy}
                selectedPathology={selectedPathology}
                onSelectPathology={handleSelectPathology}
              />

              <DescriptionPanel
                description={analysis.description}
                disclaimer={disclaimer}
                modelDisplayName={analysis.model_used.display_name}
              />
            </>
          ) : isAnalyzing ? (
            <div className="space-y-4">
              <div className="h-64 animate-pulse rounded-2xl border border-slate-800 bg-[#111827] p-4" />
              <div className="h-56 animate-pulse rounded-2xl border border-slate-800 bg-[#111827] p-4" />
            </div>
          ) : (
            <div className="rounded-2xl border border-slate-800/90 bg-[#111827]/70 p-6 text-xs leading-relaxed text-slate-400">
              <h3 className="mb-2 text-sm font-semibold text-slate-200">
                Clinical Evaluation &amp; Explainability Workflow
              </h3>
              <ol className="list-decimal space-y-2 pl-4">
                <li>
                  <strong className="text-slate-200">Select Backbone:</strong> Switch seamlessly
                  between fine-tuned{" "}
                  <span className="font-mono text-slate-300">Swin-Tiny ViT</span>,{" "}
                  <span className="font-mono text-slate-300">DenseNet-121</span>, and the external{" "}
                  <span className="font-mono text-slate-300">TorchXRayVision</span> reference model.
                </li>
                <li>
                  <strong className="text-slate-200">Inspect Calibrated Probabilities:</strong>{" "}
                  Compare post-hoc Platt-scaled probabilities against per-class Youden&apos;s J
                  operating thresholds across the 5 CheXpert competition pathologies.
                </li>
                <li>
                  <strong className="text-slate-200">Audit Spatial Focus:</strong> Blend 512×512
                  RGBA Grad-CAM++ overlays at 60 FPS client-side and verify anatomical zone
                  alignment against the deterministic structured report.
                </li>
              </ol>
            </div>
          )}
        </div>
      </div>

      {/* Bottom Full-Width Inference Telemetry Strip */}
      {analysis && (
        <InferenceTelemetryBar
          requestId={analysis.request_id}
          timestampUtc={analysis.timestamp_utc}
          modelUsed={analysis.model_used}
          metadata={analysis.inference_metadata}
        />
      )}
    </main>
  );
}
