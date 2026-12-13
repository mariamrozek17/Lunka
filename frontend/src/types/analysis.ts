import { z } from "zod";
import {
  AnalyzeResponseSchema,
  BenchmarkMetricsSchema,
  ConfidenceTierSchema,
  DescriptionSchema,
  DisclaimerSchema,
  ErrorBodySchema,
  ErrorResponseSchema,
  ExplainabilitySchema,
  HealthResponseSchema,
  HeatmapEntrySchema,
  InferenceMetadataSchema,
  InputMetadataSchema,
  ModelInfoSchema,
  ModelsResponseSchema,
  ModelUsedSchema,
  PredictionSchema,
  QualityWarningSchema,
} from "@/lib/schemas";

export type Disclaimer = z.infer<typeof DisclaimerSchema>;
export type ErrorBody = z.infer<typeof ErrorBodySchema>;
export type ErrorResponse = z.infer<typeof ErrorResponseSchema>;
export type QualityWarning = z.infer<typeof QualityWarningSchema>;
export type HealthResponse = z.infer<typeof HealthResponseSchema>;
export type BenchmarkMetrics = z.infer<typeof BenchmarkMetricsSchema>;
export type ModelInfo = z.infer<typeof ModelInfoSchema>;
export type ModelsResponse = z.infer<typeof ModelsResponseSchema>;
export type ModelUsed = z.infer<typeof ModelUsedSchema>;
export type InputMetadata = z.infer<typeof InputMetadataSchema>;
export type ConfidenceTier = z.infer<typeof ConfidenceTierSchema>;
export type Prediction = z.infer<typeof PredictionSchema>;
export type HeatmapEntry = z.infer<typeof HeatmapEntrySchema>;
export type Explainability = z.infer<typeof ExplainabilitySchema>;
export type Description = z.infer<typeof DescriptionSchema>;
export type InferenceMetadata = z.infer<typeof InferenceMetadataSchema>;
export type AnalyzeResponse = z.infer<typeof AnalyzeResponseSchema>;

export type ExplainClassesMode = "positive_or_top1" | "all" | "none";
export type HeatmapColormap = "inferno" | "turbo" | "jet";

export interface SamplePreset {
  id: string;
  label: string;
  subtitle: string;
  filename: string;
  url: string;
}
