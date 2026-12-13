import { z } from "zod";

export const DisclaimerSchema = z.object({
  regulatory_classification: z.string(),
  title: z.string(),
  message: z.string(),
});

export const ErrorBodySchema = z.object({
  code: z.string(),
  message: z.string(),
  request_id: z.string(),
  details: z.record(z.string(), z.unknown()).nullable().optional(),
});

export const ErrorResponseSchema = z.object({
  error: ErrorBodySchema,
  disclaimer: DisclaimerSchema,
});

export const QualityWarningSchema = z.object({
  code: z.string(),
  severity: z.enum(["info", "warning"]),
  message: z.string(),
});

export const HealthResponseSchema = z.object({
  status: z.enum(["healthy", "degraded"]),
  service_version: z.string(),
  device: z.string(),
  gpu_name: z.string().nullable().optional(),
  loaded_models: z.array(z.string()),
  uptime_seconds: z.number(),
});

export const BenchmarkMetricsSchema = z.object({
  gold_test_macro_auroc: z.number().nullable().optional(),
  internal_test_macro_auroc: z.number().nullable().optional(),
});

export const ModelInfoSchema = z.object({
  model_id: z.string(),
  display_name: z.string(),
  family: z.string(),
  architecture: z.string(),
  input_size: z.array(z.number()),
  is_reference: z.boolean(),
  is_loaded: z.boolean(),
  target_pathologies: z.array(z.string()),
  benchmark_metrics: BenchmarkMetricsSchema,
  calibration_method: z.string(),
  threshold_strategy: z.string(),
});

export const ModelsResponseSchema = z.object({
  models: z.array(ModelInfoSchema),
  disclaimer: DisclaimerSchema,
});

export const ModelUsedSchema = z.object({
  model_id: z.string(),
  display_name: z.string(),
  family: z.string(),
  version: z.string(),
});

export const InputMetadataSchema = z.object({
  filename: z.string(),
  detected_format: z.enum(["PNG", "JPEG"]),
  original_dimensions: z.array(z.number()),
  processed_dimensions: z.array(z.number()),
  display_preview_base64: z.string(),
  aspect_ratio: z.number(),
});

export const ConfidenceTierSchema = z.enum(["HIGH", "MODERATE", "BORDERLINE", "LOW"]);

export const PredictionSchema = z.object({
  pathology: z.string(),
  raw_logit: z.number(),
  calibrated_probability: z.number(),
  threshold: z.number(),
  is_positive: z.boolean(),
  confidence_tier: ConfidenceTierSchema,
});

export const HeatmapEntrySchema = z.object({
  heatmap_rgba_base64: z.string(),
  spatial_zones: z.array(z.string()),
  peak_activation_coords: z.array(z.number()),
  mean_activation: z.number(),
});

export const ExplainabilitySchema = z.object({
  method: z.literal("GradCAMPlusPlus"),
  colormap: z.string(),
  overlay_resolution: z.array(z.number()),
  heatmaps: z.record(z.string(), HeatmapEntrySchema),
});

export const DescriptionSchema = z.object({
  generator_mode: z.string(),
  summary: z.string(),
  findings: z.array(z.string()),
  impression: z.string(),
  limitations_notice: z.string(),
});

export const InferenceMetadataSchema = z.object({
  device: z.string(),
  calibration_method: z.string(),
  threshold_strategy: z.string(),
  explain_classes: z.string(),
  total_latency_ms: z.number(),
  preprocessing_ms: z.number(),
  forward_pass_ms: z.number(),
  gradcam_ms: z.number(),
  description_ms: z.number(),
});

export const AnalyzeResponseSchema = z.object({
  request_id: z.string(),
  timestamp_utc: z.string(),
  model_used: ModelUsedSchema,
  input_metadata: InputMetadataSchema,
  quality_warnings: z.array(QualityWarningSchema),
  predictions: z.array(PredictionSchema),
  explainability: ExplainabilitySchema,
  description: DescriptionSchema,
  inference_metadata: InferenceMetadataSchema,
  disclaimer: DisclaimerSchema,
});
