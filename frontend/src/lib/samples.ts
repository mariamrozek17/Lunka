import { UI_COPY, type Locale } from "@/lib/i18n";
import type { SamplePreset } from "@/types/analysis";

export const SAMPLE_PRESETS: SamplePreset[] = [
  {
    id: "effusion",
    label: "Effusion",
    subtitle: "Pleural Effusion",
    filename: "sample_effusion.jpg",
    url: "/samples/sample_effusion.jpg",
  },
  {
    id: "cardiomegaly_edema",
    label: "Cardiomegaly + Edema",
    subtitle: "Cardiomegaly / Edema",
    filename: "sample_cardiomegaly_edema.jpg",
    url: "/samples/sample_cardiomegaly_edema.jpg",
  },
  {
    id: "normal",
    label: "Normal Baseline",
    subtitle: "No Target Finding",
    filename: "sample_normal.jpg",
    url: "/samples/sample_normal.jpg",
  },
];

const MAX_CLIENT_BYTES = 15 * 1024 * 1024;
const ALLOWED_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/jpg"]);
const ALLOWED_EXTENSIONS = /\.(png|jpe?g)$/i;

export function validateClientXRayFile(file: File, locale: Locale = "pl"): string | null {
  const validType =
    ALLOWED_MIME_TYPES.has(file.type.toLowerCase()) || ALLOWED_EXTENSIONS.test(file.name);
  if (!validType) {
    return UI_COPY[locale].errUnsupportedFile(file.name);
  }
  if (file.size > MAX_CLIENT_BYTES) {
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    return UI_COPY[locale].errFileTooLarge(file.name, sizeMb);
  }
  return null;
}

export async function fetchSamplePresetFile(preset: SamplePreset): Promise<File> {
  const res = await fetch(preset.url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  const blob = await res.blob();
  return new File([blob], preset.filename, { type: "image/jpeg" });
}
