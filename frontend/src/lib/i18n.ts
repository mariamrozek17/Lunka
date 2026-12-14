import type {
  AnalyzeResponse,
  HeatmapColormap,
  HeatmapEntry,
  ModelUsed,
  Prediction,
} from "@/types/analysis";

export type Locale = "pl" | "en";

export const TARGET_PATHOLOGY_KEYS = [
  "Atelectasis",
  "Cardiomegaly",
  "Consolidation",
  "Edema",
  "Pleural Effusion",
] as const;

export const MODEL_OPERATING_THRESHOLDS: Record<string, Record<string, number>> = {
  swin_tiny_chexpert: {
    Atelectasis: 0.19457303573827087,
    Cardiomegaly: 0.1398668552763617,
    Consolidation: 0.07120903503412314,
    Edema: 0.2988245687334654,
    "Pleural Effusion": 0.4304878258475717,
  },
  densenet121_chexpert: {
    Atelectasis: 0.1969060196677718,
    Cardiomegaly: 0.1251642862409991,
    Consolidation: 0.07895920567742125,
    Edema: 0.24294750576089955,
    "Pleural Effusion": 0.385512740333754,
  },
  xrv_densenet121_chex: {
    Atelectasis: 0.19889689981937408,
    Cardiomegaly: 0.1971236914396286,
    Consolidation: 0.05710573121905327,
    Edema: 0.14352169632911682,
    "Pleural Effusion": 0.2721267640590668,
  },
};

const PATHOLOGY_LABELS: Record<string, Record<Locale, string>> = {
  Atelectasis: { pl: "Niedodma", en: "Atelectasis" },
  Cardiomegaly: { pl: "Kardiomegalia", en: "Cardiomegaly" },
  Consolidation: { pl: "Konsolidacja", en: "Consolidation" },
  Edema: { pl: "Obrzęk płuc", en: "Edema" },
  "Pleural Effusion": { pl: "Wysięk opłucnowy", en: "Pleural Effusion" },
};

const ZONE_LABELS: Record<string, Record<Locale, string>> = {
  "Right Upper Zone": { pl: "Prawa strefa górna", en: "Right Upper Zone" },
  "Right Mid Zone": { pl: "Prawa strefa środkowa", en: "Right Mid Zone" },
  "Right Lower Zone": { pl: "Prawa strefa dolna", en: "Right Lower Zone" },
  "Left Upper Zone": { pl: "Lewa strefa górna", en: "Left Upper Zone" },
  "Left Mid Zone": { pl: "Lewa strefa środkowa", en: "Left Mid Zone" },
  "Left Lower Zone": { pl: "Lewa strefa dolna", en: "Left Lower Zone" },
  "Central / Cardiomediastinal Zone": {
    pl: "Strefa centralna / śródpiersie",
    en: "Central / Cardiomediastinal Zone",
  },
  Cardiomediastinal: {
    pl: "Strefa centralna / śródpiersie",
    en: "Cardiomediastinal",
  },
};

export interface SvgZoneItem {
  key: string;
  x: number;
  y: number;
  w: number;
  h: number;
  tx: number;
  ty: number;
  card: boolean;
  label: Record<Locale, string>;
  fontSize: Record<Locale, string>;
}

export const SVG_ZONE_ITEMS: SvgZoneItem[] = [
  {
    key: "Right Upper Zone",
    x: 1.5,
    y: 2.2,
    w: 15.2,
    h: 4.4,
    tx: 2.5,
    ty: 5.3,
    card: false,
    label: { pl: "P GÓRNA", en: "R UPPER" },
    fontSize: { pl: "2.75", en: "2.8" },
  },
  {
    key: "Right Mid Zone",
    x: 1.5,
    y: 35.2,
    w: 19.6,
    h: 4.4,
    tx: 2.5,
    ty: 38.3,
    card: false,
    label: { pl: "P ŚRODKOWA", en: "R MID" },
    fontSize: { pl: "2.65", en: "2.8" },
  },
  {
    key: "Right Lower Zone",
    x: 1.5,
    y: 69.2,
    w: 15.2,
    h: 4.4,
    tx: 2.5,
    ty: 72.3,
    card: false,
    label: { pl: "P DOLNA", en: "R LOWER" },
    fontSize: { pl: "2.75", en: "2.8" },
  },
  {
    key: "Left Upper Zone",
    x: 83.3,
    y: 2.2,
    w: 15.2,
    h: 4.4,
    tx: 84.3,
    ty: 5.3,
    card: false,
    label: { pl: "L GÓRNA", en: "L UPPER" },
    fontSize: { pl: "2.75", en: "2.8" },
  },
  {
    key: "Left Mid Zone",
    x: 78.9,
    y: 35.2,
    w: 19.6,
    h: 4.4,
    tx: 79.9,
    ty: 38.3,
    card: false,
    label: { pl: "L ŚRODKOWA", en: "L MID" },
    fontSize: { pl: "2.65", en: "2.8" },
  },
  {
    key: "Left Lower Zone",
    x: 83.3,
    y: 69.2,
    w: 15.2,
    h: 4.4,
    tx: 84.3,
    ty: 72.3,
    card: false,
    label: { pl: "L DOLNA", en: "L LOWER" },
    fontSize: { pl: "2.75", en: "2.8" },
  },
  {
    key: "Central / Cardiomediastinal Zone",
    x: 35.6,
    y: 79.8,
    w: 28.8,
    h: 4.4,
    tx: 36.6,
    ty: 82.9,
    card: true,
    label: { pl: "ŚRÓDPIERSIE", en: "CARDIOMEDIASTINAL" },
    fontSize: { pl: "2.75", en: "2.65" },
  },
];

const MODEL_SHORT_LABELS: Record<string, Record<Locale, string>> = {
  swin_tiny_chexpert: { pl: "Swin-Tiny", en: "Swin-Tiny" },
  densenet121_chexpert: { pl: "DenseNet-121", en: "DenseNet-121" },
  xrv_densenet121_chex: { pl: "XRV Ref", en: "XRV Ref" },
};

const MODEL_FULL_LABELS: Record<string, Record<Locale, string>> = {
  swin_tiny_chexpert: { pl: "Swin-Tiny · CheXpert", en: "Swin-Tiny · CheXpert" },
  densenet121_chexpert: { pl: "DenseNet-121 · CheXpert", en: "DenseNet-121 · CheXpert" },
  xrv_densenet121_chex: {
    pl: "DenseNet-121 · Referencja XRV",
    en: "DenseNet-121 · XRV Reference",
  },
};

export const OOD_COPY: Record<
  string,
  Record<Locale, { title: string; description: string }>
> = {
  COLOR_IMAGE_DETECTED: {
    pl: {
      title: "Wykryto obraz kolorowy",
      description:
        "Przesłany obraz wykazuje nasycenie barw. Standardowe zdjęcia RTG klatki piersiowej są w skali szarości — zweryfikuj plik źródłowy.",
    },
    en: {
      title: "Color Image Detected",
      description:
        "Uploaded image exhibits non-trivial color saturation. Standard chest radiographs are grayscale; verify the uploaded file.",
    },
  },
  SUSPECTED_NON_CXR_OOD: {
    pl: {
      title: "Podejrzenie obrazu spoza domeny RTG (OOD)",
      description:
        "Parametry obrazu odbiegają od typowych zdjęć RTG klatki piersiowej (proporcje, rozkład jasności lub białe obramowanie). Predykcje mogą być obarczone błędem.",
    },
    en: {
      title: "Suspected Non-CXR Input (OOD)",
      description:
        "Image properties differ from typical chest radiographs (aspect ratio, intensity entropy, or white borders). Predictions may be unreliable.",
    },
  },
  LOW_RESOLUTION: {
    pl: {
      title: "Niska rozdzielczość obrazu",
      description:
        "Rozdzielczość wejściowa jest poniżej zalecanego minimum (224 px na krótszym boku); drobne zmiany miąższowe mogą być słabiej widoczne.",
    },
    en: {
      title: "Low Image Resolution",
      description:
        "Input dimensions are below the recommended 224 px baseline on the shorter side; subtle abnormalities may be attenuated.",
    },
  },
};

export const PRESET_COPY: Record<
  string,
  Record<Locale, { label: string; compactLabel: string; subtitle: string }>
> = {
  effusion: {
    pl: {
      label: "Wysięk opłucnowy",
      compactLabel: "Wysięk",
      subtitle: "Wysięk opłucnowy",
    },
    en: {
      label: "Pleural Effusion",
      compactLabel: "Effusion",
      subtitle: "Pleural Effusion",
    },
  },
  cardiomegaly_edema: {
    pl: {
      label: "Kardiomegalia + Obrzęk",
      compactLabel: "Kardio + Obrzęk",
      subtitle: "Kardiomegalia / Obrzęk płuc",
    },
    en: {
      label: "Cardiomegaly + Edema",
      compactLabel: "Cardio + Edema",
      subtitle: "Cardiomegaly / Edema",
    },
  },
  normal: {
    pl: {
      label: "Prawidłowy obraz",
      compactLabel: "Norma",
      subtitle: "Brak badanych patologii",
    },
    en: {
      label: "Normal Baseline",
      compactLabel: "Normal",
      subtitle: "No Target Finding",
    },
  },
};

export const UI_COPY = {
  pl: {
    headerAriaLabel: "Nagłówek stacji roboczej i wybór modelu",
    backboneGroupLabel: "Architektura sieci neuronowej",
    loadingBackbones: "ŁADOWANIE MODELI...",
    scopeGroupLabel: "Zakres Grad-CAM++",
    scopeTop1Pos: "Top-1 / Dodatnie",
    scopeAll5: "Wszystkie 5",
    scopeOff: "Wył.",
    colormapAriaLabel: "Paleta mapy ciepła",
    colormaps: {
      inferno: "Inferno",
      turbo: "Turbo",
      jet: "Jet",
    } satisfies Record<HeatmapColormap, string>,
    languageGroupLabel: "Język interfejsu",

    consentAriaTitle: "OBOWIĄZKOWA KLAUZULA BEZPIECZEŃSTWA I ETYKI",
    consentHeading: "LUNKA · Badawcza stacja robocza PACS",
    consentIntroLead: "System uruchamia eksperymentalne głębokie sieci neuronowe (",
    consentIntroTail: ") wyłącznie do celów badawczych i edukacyjnych w ramach pracy dyplomowej.",
    consentBullet1Title: "WYNIK NIEDIAGNOSTYCZNY:",
    consentBullet1Body:
      "Oprogramowanie nie jest certyfikowanym wyrobem medycznym (brak rejestracji FDA ani oznaczenia CE MDR). Nie wolno używać go do triażu, rozpoznania ani opieki nad pacjentem.",
    consentBullet2Title: "BRAK DANYCH WRAŻLIWYCH (PHI):",
    consentBullet2Body:
      "Wgrywaj wyłącznie zanonimizowane radiogramy. Obrazy przetwarzane są wyłącznie w pamięci operacyjnej RAM i nie są zapisywane na dysku.",
    consentBullet3Title: "ZAMKNIĘTY ZAKRES 5 KLAS:",
    consentBullet3Body: "Model ocenia wyłącznie klasy: ",
    consentPathologyList:
      "Niedodma, Kardiomegalia, Konsolidacja, Obrzęk płuc, Wysięk opłucnowy",
    consentAccept: "Akceptuję i przechodzę do analizy",

    standbyStatus: "BRAK AKTYWNEGO BADANIA",
    loadRadiographBtn: "Wczytaj radiogram (PNG / JPEG)",
    referenceCasesLabel: "Przypadki referencyjne:",
    presetLoading: "Wczytywanie...",
    presetFetchError: (label: string) => `Nie udało się wczytać przypadku wzorcowego „${label}”.`,

    backendLoading: "Łączenie z usługą inferencji · ładowanie wag sieci neuronowych...",
    backendOfflinePrefix: "Brak połączenia z usługą FastAPI pod adresem",
    retryBtn: "Ponów",

    studyInputLabel: "WYBÓR BADANIA",
    uploadBtn: "WGRAJ PLIK",
    runningHeadline: "Wykonywanie inferencji i Grad-CAM++",
    runningSub: "Przetwarzanie w pamięci RAM · kalibracja Platta · mapa 512×512",

    lightboxAriaLabel: "Przeglądarka PACS radiogramu i mapy Grad-CAM++",
    dropReplaceOverlay: "Upuść radiogram do analizy",
    plattScaling: "KALIBRACJA PLATTA",
    rawSigmoid: "SUROWY SIGMOID",
    opacityLabel: "KRYCIE",
    opacityOff: "WYŁ.",
    toggleHeatmap: "MAPA CIEPŁA [H]",
    toggleZoneGrid: "SIATKA 6 STREF [G]",
    replaceImage: "ZMIEŃ OBRAZ",
    previewAlt: (filename: string) => `Wyrównany podgląd RTG klatki piersiowej (${filename})`,
    heatmapAlt: (pathologyLabel: string) => `Nakładka mapy ciepła Grad-CAM++ dla: ${pathologyLabel}`,

    findingsHeader: "MACIERZ WYNIKÓW · 5 KLAS",
    calShortPlatt: "PLATT",
    calShortRaw: "SUROWY",
    thrShortYouden: "YOUDEN J",
    thrShortXrv: "PRÓG XRV",
    thresholdPrefix: "PRÓG",
    thresholdTooltip: (pct: string) => `Próg operacyjny: ${pct}%`,
    camComputing: "· CAM...",

    reportHeading: "AUTOMATYCZNE PODSUMOWANIE WYNIKÓW",
    copyReport: "Kopiuj opis",
    copiedReport: "Skopiowano z klauzulą",
    summaryHeading: "PODSUMOWANIE",
    findingsHeading: "OPIS ZMIAN I UWAGA PRZESTRZENNA",
    impressionHeading: "WNIOSKI",
    limitationPrefix: "Ograniczenie:",
    copyDisclaimerBanner: "[WYŁĄCZNIE DO CELÓW BADAWCZYCH I EDUKACYJNYCH — NIE STANOWI OPISU KLINICZNEGO]",
    copyModelLabel: "Model",
    copyDisclaimerHeader: "KLAUZULA I OGRANICZENIA",
    copyDefaultDisclaimerTitle: "Wynik wyłącznie badawczy",
    copyDefaultDisclaimerMsg:
      "Analiza wygenerowana przez eksperymentalną sieć neuronową wyłącznie w celach badawczych i edukacyjnych. Nie stanowi certyfikowanego narzędzia diagnostycznego.",

    scopeHeading: "ZAKRES OCENIANYCH KLAS · 5",
    shortcutsHeading: "SKRÓTY KLAWISZOWE",
    shortcutH: "[H] Mapa ciepła",
    shortcutG: "[G] Siatka 6 stref",
    shortcutDigits: "[1–5] Wybór klasy",
    ramPrivacyFooter: "Przetwarzanie w pamięci RAM · brak zapisu na dysk",

    errUnsupportedFile: (name: string) =>
      `Nieobsługiwany plik „${name}”. Obsługiwane są wyłącznie zdjęcia RTG w formacie PNG i JPEG.`,
    errFileTooLarge: (name: string, sizeMb: string) =>
      `Plik „${name}” (${sizeMb} MB) przekracza limit 15 MB.`,
  },
  en: {
    headerAriaLabel: "Workstation Header and Model Controls",
    backboneGroupLabel: "Neural Network Backbone",
    loadingBackbones: "LOADING BACKBONES...",
    scopeGroupLabel: "Grad-CAM++ Scope",
    scopeTop1Pos: "Top-1 / Pos",
    scopeAll5: "All 5",
    scopeOff: "Off",
    colormapAriaLabel: "Heatmap Colormap",
    colormaps: {
      inferno: "Inferno",
      turbo: "Turbo",
      jet: "Jet",
    } satisfies Record<HeatmapColormap, string>,
    languageGroupLabel: "Interface Language",

    consentAriaTitle: "MANDATORY SAFETY & ETHICS GATE",
    consentHeading: "LUNKA · Research & Educational PACS Workstation",
    consentIntroLead: "This workstation runs experimental deep neural networks (",
    consentIntroTail: ") strictly for academic thesis demonstration.",
    consentBullet1Title: "NON-DIAGNOSTIC OUTPUT:",
    consentBullet1Body:
      "Not a certified medical device (not FDA-cleared or EU MDR CE-marked). Never use for clinical triage, diagnosis, or patient care.",
    consentBullet2Title: "NO PROTECTED HEALTH INFORMATION (PHI):",
    consentBullet2Body:
      "Upload only de-identified radiographs. Images are processed strictly in volatile memory and never persisted to disk.",
    consentBullet3Title: "BOUNDED 5-CLASS SCOPE:",
    consentBullet3Body: "Evaluates only: ",
    consentPathologyList:
      "Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion",
    consentAccept: "Acknowledge & Enter Workstation",

    standbyStatus: "NO ACTIVE STUDY",
    loadRadiographBtn: "Load Radiograph (PNG / JPEG)",
    referenceCasesLabel: "Reference cases:",
    presetLoading: "Loading...",
    presetFetchError: (label: string) => `Failed to load sample radiograph "${label}".`,

    backendLoading: "Connecting to inference service · loading neural network weights...",
    backendOfflinePrefix: "Unable to reach FastAPI service at",
    retryBtn: "Retry",

    studyInputLabel: "Study Input",
    uploadBtn: "Upload",
    runningHeadline: "Running Inference & Grad-CAM++",
    runningSub: "Volatile RAM preprocessing · calibrated forward pass · 512×512 overlay",

    lightboxAriaLabel: "Radiograph and Grad-CAM++ PACS Lightbox",
    dropReplaceOverlay: "Drop Radiograph to Analyze",
    plattScaling: "PLATT SCALING",
    rawSigmoid: "RAW SIGMOID",
    opacityLabel: "Opacity",
    opacityOff: "OFF",
    toggleHeatmap: "Heatmap [H]",
    toggleZoneGrid: "6-Zone Grid [G]",
    replaceImage: "Replace Image",
    previewAlt: (filename: string) => `Aligned chest X-ray preview (${filename})`,
    heatmapAlt: (pathologyLabel: string) => `Grad-CAM++ heatmap overlay for ${pathologyLabel}`,

    findingsHeader: "Findings Matrix · 5 Targets",
    calShortPlatt: "PLATT",
    calShortRaw: "RAW SIGMOID",
    thrShortYouden: "YOUDEN J",
    thrShortXrv: "XRV THR",
    thresholdPrefix: "THR",
    thresholdTooltip: (pct: string) => `Operating threshold: ${pct}%`,
    camComputing: "· CAM...",

    reportHeading: "Automated Findings Summary",
    copyReport: "Copy Report",
    copiedReport: "Copied w/ Disclaimer",
    summaryHeading: "Summary",
    findingsHeading: "Findings & Regional Attention",
    impressionHeading: "Impression",
    limitationPrefix: "Limitation:",
    copyDisclaimerBanner: "[RESEARCH & EDUCATIONAL OUTPUT ONLY — NOT A CLINICAL RADIOLOGY REPORT]",
    copyModelLabel: "Model",
    copyDisclaimerHeader: "LIMITATIONS & DISCLAIMER",
    copyDefaultDisclaimerTitle: "Non-Diagnostic Research Output",
    copyDefaultDisclaimerMsg:
      "This analysis is generated by an experimental neural network for research and educational purposes only. It is not a certified medical device and must not be used for clinical diagnosis or patient care.",

    scopeHeading: "TARGET PATHOLOGIES · 5",
    shortcutsHeading: "KEYBOARD SHORTCUTS",
    shortcutH: "[H] Heatmap",
    shortcutG: "[G] 6-Zone Grid",
    shortcutDigits: "[1–5] Select Class",
    ramPrivacyFooter: "In-memory processing · zero disk storage",

    errUnsupportedFile: (name: string) =>
      `Unsupported file "${name}". Only PNG and JPEG chest radiographs are supported.`,
    errFileTooLarge: (name: string, sizeMb: string) =>
      `File "${name}" (${sizeMb} MB) exceeds the 15 MB upload limit.`,
  },
} as const;

export function localizePathology(pathology: string, locale: Locale): string {
  return PATHOLOGY_LABELS[pathology]?.[locale] ?? pathology;
}

export function localizeZone(zone: string, locale: Locale): string {
  return ZONE_LABELS[zone]?.[locale] ?? zone;
}

export function getShortModelLabel(modelId: string, fallback: string, locale: Locale): string {
  return MODEL_SHORT_LABELS[modelId]?.[locale] ?? fallback;
}

export function getFullModelLabel(modelId: string, fallback: string, locale: Locale): string {
  return MODEL_FULL_LABELS[modelId]?.[locale] ?? fallback;
}

export function formatNaturalList(items: string[], locale: Locale): string {
  if (items.length === 0) return "";
  if (items.length === 1) return items[0];
  const conj = locale === "pl" ? "i" : "and";
  if (items.length === 2) return `${items[0]} ${conj} ${items[1]}`;
  if (locale === "pl") {
    return `${items.slice(0, -1).join(", ")} i ${items[items.length - 1]}`;
  }
  return `${items.slice(0, -1).join(", ")}, and ${items[items.length - 1]}`;
}

export interface LocalizedReport {
  summary: string;
  findings: string[];
  impression: string;
  limitationsNotice: string;
  modelLabel: string;
}

export function buildLocalizedReport(
  params: {
    modelUsed: ModelUsed;
    predictions: Prediction[];
    heatmaps: Record<string, HeatmapEntry>;
    calibrationMethod: AnalyzeResponse["inference_metadata"]["calibration_method"];
  },
  locale: Locale,
): LocalizedReport {
  const { modelUsed, predictions, heatmaps, calibrationMethod } = params;
  const modelLabel = getFullModelLabel(modelUsed.model_id, modelUsed.display_name, locale);

  const positives = predictions.filter((p) => p.is_positive);
  const borderline = predictions.filter(
    (p) => !p.is_positive && p.calibrated_probability >= p.threshold * 0.75,
  );
  const low = predictions.filter(
    (p) => !p.is_positive && p.calibrated_probability < p.threshold * 0.75,
  );

  const calTag =
    calibrationMethod === "platt_scaling"
      ? locale === "pl"
        ? "kalibracja Platta"
        : "Platt calibration"
      : locale === "pl"
        ? "surowy sigmoid"
        : "raw sigmoid";

  let summary: string;
  if (positives.length > 0) {
    const posList = formatNaturalList(
      positives.map((p) => localizePathology(p.pathology, locale)),
      locale,
    );
    summary =
      locale === "pl"
        ? `Automatyczna analiza badawcza (${modelLabel}, ${calTag}) wykryła ${positives.length} klasę/y powyżej skalibrowanego progu operacyjnego: ${posList}.`
        : `Automated research analysis (${modelLabel}, ${calTag}) identified ${positives.length} target finding(s) exceeding calibrated operating thresholds: ${posList}.`;
  } else {
    summary =
      locale === "pl"
        ? `Automatyczna analiza badawcza (${modelLabel}, ${calTag}) nie wykazała żadnej z 5 ocenianych patologii powyżej skalibrowanych progów operacyjnych.`
        : `Automated research analysis (${modelLabel}, ${calTag}) did not identify any of the 5 target findings above calibrated operating thresholds.`;
  }

  const findings: string[] = [];
  for (const pred of [...positives, ...borderline]) {
    const name = localizePathology(pred.pathology, locale);
    const probPct = (pred.calibrated_probability * 100).toFixed(1);
    const thrPct = (pred.threshold * 100).toFixed(1);
    const isBorder = !pred.is_positive;
    const isHigh = pred.is_positive && pred.confidence_tier === "HIGH";

    let lead: string;
    if (locale === "pl") {
      if (isHigh) {
        lead = `${name}: wysokie prawdopodobieństwo (${probPct}%, próg ${thrPct}%)`;
      } else if (!isBorder) {
        lead = `${name}: umiarkowane prawdopodobieństwo (${probPct}%, próg ${thrPct}%)`;
      } else {
        lead = `${name}: sygnał graniczny (${probPct}%, poniżej progu ${thrPct}%)`;
      }
    } else if (isHigh) {
      lead = `${name}: High calibrated confidence (${probPct}%, threshold ${thrPct}%)`;
    } else if (!isBorder) {
      lead = `${name}: Moderate calibrated confidence (${probPct}%, threshold ${thrPct}%)`;
    } else {
      lead = `${name}: Borderline signal (${probPct}%, below threshold ${thrPct}%)`;
    }

    const hm = heatmaps[pred.pathology];
    const zones = hm?.spatial_zones ?? [];
    if (zones.length > 0) {
      const zoneText = formatNaturalList(
        zones.map((z) => localizeZone(z, locale)),
        locale,
      );
      findings.push(
        locale === "pl"
          ? `${lead}; uwaga Grad-CAM++ skupiona w obszarze: ${zoneText}.`
          : `${lead}; Grad-CAM++ attention concentrated in the ${zoneText}.`,
      );
    } else if (isBorder) {
      findings.push(
        locale === "pl"
          ? `${lead}; wymaga korelacji wzrokowej bez przekroczenia punktu operacyjnego.`
          : `${lead}; warrants visual correlation without exceeding operating point.`,
      );
    } else {
      findings.push(`${lead}.`);
    }
  }

  if (low.length > 0) {
    const lowItems = low.map(
      (p) => `${localizePathology(p.pathology, locale)} (${(p.calibrated_probability * 100).toFixed(1)}%)`,
    );
    const lowList = formatNaturalList(lowItems, locale);
    findings.push(
      locale === "pl"
        ? `${lowList}: niskie prawdopodobieństwo poniżej progów operacyjnych.`
        : `${lowList}: Low calibrated confidence below operating thresholds.`,
    );
  }

  let impression: string;
  if (positives.length > 0) {
    const parts = positives.map((pred) => {
      const name = localizePathology(pred.pathology, locale);
      const zones = heatmaps[pred.pathology]?.spatial_zones ?? [];
      if (zones.length > 0) {
        const zStr = formatNaturalList(
          zones.map((z) => localizeZone(z, locale)),
          locale,
        );
        return `${name} (${zStr})`;
      }
      return name;
    });
    const partsText = formatNaturalList(parts, locale);
    impression =
      locale === "pl"
        ? `Odchylenia przekraczające progi operacyjne: ${partsText} w zamkniętym zakresie 5 badanych klas.`
        : `Findings exceeding operating thresholds: ${partsText} within the 5-pathology research scope.`;
  } else {
    impression =
      locale === "pl"
        ? "Brak patologii przekraczających skalibrowane progi operacyjne w zakresie 5 badanych klas."
        : "No target pathologies exceeded calibrated operating thresholds within the 5-pathology research scope.";
  }

  const limitationsNotice =
    locale === "pl"
      ? "Opis wygenerowany deterministycznie wyłącznie na podstawie prawdopodobieństw 5 klas oraz map aktywacji Grad-CAM++. Nie jest wyrobem medycznym i nie może stanowić podstawy decyzji klinicznych."
      : "Deterministic output grounded strictly in calibrated 5-class probabilities and Grad-CAM++ spatial activation. Not a certified medical device and must not guide clinical decisions.";

  return {
    summary,
    findings,
    impression,
    limitationsNotice,
    modelLabel,
  };
}
