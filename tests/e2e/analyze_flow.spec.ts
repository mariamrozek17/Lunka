import path from "node:path";
import zlib from "node:zlib";
import { expect, test } from "@playwright/test";

const SAMPLE_EFFUSION_PATH = path.resolve(
  __dirname,
  "../../frontend/public/samples/sample_effusion.jpg",
);

/**
 * Build a minimal uncompressed valid RGB PNG buffer in memory for OOD color testing
 * without requiring external fixture files or touching disk.
 */
function createSyntheticColorPngBuffer(width = 128, height = 128): Buffer {
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    crcTable[n] = c >>> 0;
  }

  const crc32 = (buf: Buffer): number => {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i += 1) {
      c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    }
    return (c ^ 0xffffffff) >>> 0;
  };

  const makeChunk = (type: string, data: Buffer): Buffer => {
    const typeBuf = Buffer.from(type, "ascii");
    const lenBuf = Buffer.alloc(4);
    lenBuf.writeUInt32BE(data.length, 0);
    const crcBuf = Buffer.alloc(4);
    crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
    return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
  };

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB color type
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const rowStride = 1 + width * 3;
  const raw = Buffer.alloc(rowStride * height);
  for (let y = 0; y < height; y += 1) {
    const rowStart = y * rowStride;
    raw[rowStart] = 0; // filter None
    for (let x = 0; x < width; x += 1) {
      const idx = rowStart + 1 + x * 3;
      // Saturated non-achromatic blue/green gradient so entropy > 2.5 and COLOR_IMAGE_DETECTED triggers
      raw[idx] = (x * 2) % 255;
      raw[idx + 1] = 200;
      raw[idx + 2] = (y * 2) % 255;
    }
  }

  const idat = zlib.deflateSync(raw);
  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

  return Buffer.concat([
    signature,
    makeChunk("IHDR", ihdr),
    makeChunk("IDAT", idat),
    makeChunk("IEND", Buffer.alloc(0)),
  ]);
}

test.describe("Lunka PACS Workstation End-to-End Flow", () => {
  test("covers safety consent, 512x512 Grad-CAM++ rendering, hotkeys, backbone switching, and OOD guards", async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];

    page.on("console", (msg) => {
      if (msg.type() === "error") {
        consoleErrors.push(msg.text());
      }
    });
    page.on("pageerror", (err) => {
      pageErrors.push(err.message);
    });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/", { waitUntil: "networkidle" });

    // a. Direct-to-Workstation Startup: minimal standby viewport without center button or sidebar footer
    await expect(page.getByTestId("disclaimer-consent-modal")).toHaveCount(0);
    await expect(page.getByTestId("study-preset-select")).toHaveCount(0);
    await expect(page.getByTestId("sample-preset-effusion")).toHaveCount(0);
    await expect(page.getByTestId("standby-upload-btn")).toHaveCount(0);
    await expect(page.getByTestId("workspace-empty-state")).toBeVisible();
    await expect(page.getByTestId("workspace-empty-state")).toContainText("BRAK AKTYWNEGO BADANIA");
    await expect(page.getByTestId("standby-pathology-list")).toContainText("ZAKRES OCENIANYCH KLAS · 5");
    await expect(page.getByTestId("standby-pathology-list")).toContainText("PRÓG 43.0%");
    await expect(page.locator("aside")).not.toContainText("Przetwarzanie w pamięci RAM");

    // Verify PL <-> EN standby switching via unified <select> before loading study
    const langSelect = page.getByTestId("lang-select");
    await expect(langSelect).toHaveValue("pl");
    await langSelect.selectOption("en");
    await expect(langSelect).toHaveValue("en");
    await expect(page.getByTestId("workspace-empty-state")).toContainText("NO ACTIVE STUDY");
    await expect(page.getByTestId("standby-pathology-list")).toContainText("TARGET PATHOLOGIES · 5");
    await expect(page.getByTestId("standby-pathology-list")).toContainText("THR 43.0%");
    await expect(page.locator("aside")).not.toContainText("In-memory processing");

    await langSelect.selectOption("pl");
    await expect(langSelect).toHaveValue("pl");
    await expect(page.getByTestId("workspace-empty-state")).toContainText("BRAK AKTYWNEGO BADANIA");

    // Verify header stays single-row at both 1440x900 and 1280x800
    const headerHeight1440 = await page.locator("header").evaluate((el) => el.getBoundingClientRect().height);
    expect(headerHeight1440).toBeLessThanOrEqual(48);

    // Verify only the 2 active calibrated models appear in header dropdown
    const modelSelect = page.getByTestId("model-select");
    await expect(page.getByTestId("explain-mode-select")).toHaveCount(0);
    await expect(page.getByTestId("colormap-select")).toHaveCount(0);
    await expect(modelSelect).toBeEnabled();
    await expect(modelSelect.locator("option")).toHaveCount(2);
    await expect(modelSelect).toContainText("Swin-Tiny");
    await expect(modelSelect).toContainText("DenseNet-121");
    await expect(modelSelect).not.toContainText("XRV Ref");
    await expect(page.getByTestId("header-upload-btn")).toBeVisible();
    await expect(langSelect).toBeVisible();

    await page.setViewportSize({ width: 1280, height: 800 });
    const headerHeight1280 = await page.locator("header").evaluate((el) => el.getBoundingClientRect().height);
    expect(headerHeight1280).toBeLessThanOrEqual(48);
    await page.setViewportSize({ width: 1440, height: 900 });

    // b. Radiograph & Grad-CAM++ Rendering: Upload effusion X-ray -> 512x512 non-black PNGs + zero scroll
    let analyzeCalls = 0;
    page.on("request", (req) => {
      if (req.url().includes("/api/v1/analyze") && req.method() === "POST") {
        analyzeCalls += 1;
      }
    });

    await page.getByTestId("xray-file-input").setInputFiles(SAMPLE_EFFUSION_PATH);

    const lightbox = page.getByTestId("gradcam-lightbox");
    await expect(lightbox).toBeVisible();

    const previewImg = page.getByTestId("radiograph-preview-img");
    const heatmapImg = page.getByTestId("gradcam-heatmap-layer");
    await expect(previewImg).toBeVisible();
    await expect(heatmapImg).toBeVisible();

    const renderStats = await page.evaluate(() => {
      const sampleImgPixels = (selector: string) => {
        const img = document.querySelector(selector) as HTMLImageElement | null;
        if (!img) return null;
        const rect = img.getBoundingClientRect();
        const canvas = document.createElement("canvas");
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        const ctx = canvas.getContext("2d");
        if (!ctx) return null;
        ctx.drawImage(img, 0, 0);
        const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
        let rgbSum = 0;
        let alphaSum = 0;
        for (let i = 0; i < data.length; i += 4) {
          rgbSum += (data[i] + data[i + 1] + data[i + 2]) / 3;
          alphaSum += data[i + 3];
        }
        const n = data.length / 4;
        return {
          complete: img.complete,
          naturalWidth: img.naturalWidth,
          naturalHeight: img.naturalHeight,
          rectWidth: rect.width,
          rectHeight: rect.height,
          rgbMean: rgbSum / n,
          alphaMean: alphaSum / n,
        };
      };

      return {
        scrollHeight: document.documentElement.scrollHeight,
        innerHeight: window.innerHeight,
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
        preview: sampleImgPixels('[data-testid="radiograph-preview-img"]'),
        heatmap: sampleImgPixels('[data-testid="gradcam-heatmap-layer"]'),
      };
    });

    expect(renderStats.scrollHeight).toBeLessThanOrEqual(renderStats.innerHeight);
    expect(renderStats.scrollWidth).toBeLessThanOrEqual(renderStats.innerWidth);
    expect(renderStats.preview).not.toBeNull();
    expect(renderStats.preview?.complete).toBe(true);
    expect(renderStats.preview?.naturalWidth).toBe(512);
    expect(renderStats.preview?.naturalHeight).toBe(512);
    expect(renderStats.preview?.rectWidth).toBeGreaterThanOrEqual(400);
    expect(renderStats.preview?.rgbMean).toBeGreaterThan(50);

    expect(renderStats.heatmap).not.toBeNull();
    expect(renderStats.heatmap?.complete).toBe(true);
    expect(renderStats.heatmap?.naturalWidth).toBe(512);
    expect(renderStats.heatmap?.naturalHeight).toBe(512);
    expect(renderStats.heatmap?.alphaMean).toBeGreaterThan(20);

    // Default locale is Polish ("pl"), row [1] is auto-selected, and removed chrome stays absent
    const lightboxSection = page.locator("section").filter({ has: lightbox });
    await expect(langSelect).toHaveValue("pl");
    await expect(page.getByTestId("replace-image-btn")).toHaveCount(0);
    await expect(page.getByTestId("copy-report-btn")).toHaveCount(0);
    await expect(lightboxSection).not.toContainText("SWIN_TINY_CHEXPERT");
    const firstRow = page.locator('[data-testid^="finding-row-"]').nth(0);
    await expect(firstRow).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByTestId("toggle-overlay-btn")).toHaveText("MAPA CIEPŁA · WYSIĘK OPŁUCNOWY");
    await expect(page.getByTestId("toggle-zone-grid-btn")).toHaveText("SIATKA 6 STREF");
    await expect(page.getByTestId("confidence-chart-panel")).toContainText("MACIERZ WYNIKÓW · 5 KLAS");
    await expect(page.getByTestId("confidence-chart-panel")).not.toContainText("· L ");
    await expect(page.getByTestId("finding-row-Pleural Effusion")).toContainText("Wysięk opłucnowy");
    await expect(page.locator('[data-testid^="finding-row-"]')).toHaveCount(5);
    const descPanel = page.getByTestId("description-panel");
    await expect(descPanel).toContainText("AUTOMATYCZNE PODSUMOWANIE WYNIKÓW");
    await expect(descPanel.locator("p")).toHaveCount(1);
    await expect(descPanel).toContainText("Pozostałe oceniane klasy");
    await expect(descPanel).not.toContainText("WNIOSKI");
    await expect(descPanel).not.toContainText("OPIS ZMIAN");
    await expect(descPanel).not.toContainText("klasę/y");
    await expect(descPanel).not.toContainText("Ograniczenie:");

    // c. Interactive PACS Controls & Hotkeys
    const callsBeforeClientControls = analyzeCalls;
    const slider = page.getByTestId("heatmap-opacity-slider");
    await slider.fill("35");
    await expect(heatmapImg).toHaveCSS("opacity", "0.35");

    // Press H to toggle heatmap off then back on (zero backend calls)
    await page.keyboard.press("h");
    await expect(heatmapImg).toHaveCSS("opacity", "0");
    await page.keyboard.press("h");
    await expect(heatmapImg).toHaveCSS("opacity", "0.35");

    // Press G to toggle 6-Zone Grid SVG + verify Polish zone labels
    await page.keyboard.press("g");
    const zoneGrid = page.getByTestId("anatomical-zone-grid");
    await expect(zoneGrid).toBeVisible();
    await expect(zoneGrid.locator("text")).toHaveCount(7);
    await expect(zoneGrid).toContainText("ŚRÓDPIERSIE");
    expect(analyzeCalls).toBe(callsBeforeClientControls);

    // Verify PL <-> EN dropdown toggle translates report, bottom button & SVG zones with zero backend calls
    await langSelect.selectOption("en");
    await expect(langSelect).toHaveValue("en");
    await expect(page.getByTestId("toggle-overlay-btn")).toHaveText(/HEATMAP · PLEURAL EFFUSION/i);
    await expect(page.getByTestId("toggle-zone-grid-btn")).toHaveText("6-Zone Grid");
    await expect(descPanel).toContainText("Automated Findings Summary");
    await expect(descPanel.locator("p")).toHaveCount(1);
    await expect(descPanel).toContainText("Above-threshold signal");
    await expect(descPanel).toContainText("remaining evaluated pathologies");
    await expect(descPanel).not.toContainText("Impression");
    await expect(descPanel).not.toContainText("Limitation:");
    await expect(zoneGrid).toContainText("CARDIOMEDIASTINAL");

    await langSelect.selectOption("pl");
    await expect(langSelect).toHaveValue("pl");
    await expect(page.getByTestId("toggle-overlay-btn")).toHaveText("MAPA CIEPŁA · WYSIĘK OPŁUCNOWY");
    await expect(descPanel).toContainText("AUTOMATYCZNE PODSUMOWANIE WYNIKÓW");
    await expect(descPanel.locator("p")).toHaveCount(1);
    await expect(zoneGrid).toContainText("ŚRÓDPIERSIE");
    expect(analyzeCalls).toBe(callsBeforeClientControls);

    // Toggle overlay OFF, then click Consolidation row -> re-enables overlay in 0 ms with ZERO backend calls
    await page.keyboard.press("h");
    await expect(heatmapImg).toHaveCSS("opacity", "0");

    await page.getByTestId("finding-row-Consolidation").click();
    await expect(page.getByTestId("finding-row-Consolidation")).toHaveAttribute("aria-pressed", "true");
    await expect(heatmapImg).toHaveCSS("opacity", "0.35");
    await expect(page.getByTestId("toggle-overlay-btn")).toHaveText("MAPA CIEPŁA · KONSOLIDACJA");
    await expect(heatmapImg).toHaveAttribute(
      "alt",
      "Nakładka mapy ciepła Grad-CAM++ dla: Konsolidacja",
    );
    expect(analyzeCalls).toBe(callsBeforeClientControls);

    // Cycle hotkeys 1..5 to verify all 5 heatmaps switch instantaneously without backend requests
    for (const digit of ["1", "2", "3", "4", "5"]) {
      const targetRow = page.locator('[data-testid^="finding-row-"]').nth(Number(digit) - 1);
      await page.keyboard.press(digit);
      await expect(targetRow).toHaveAttribute("aria-pressed", "true");
      await expect(heatmapImg).toHaveCSS("opacity", "0.35");
    }
    expect(analyzeCalls).toBe(callsBeforeClientControls);

    // d. Backbone Dropdown Switching between Swin-Tiny and DenseNet-121
    await modelSelect.selectOption("densenet121_chexpert");
    await expect(modelSelect).toHaveValue("densenet121_chexpert");
    await expect(page.getByTestId("calibration-method-badge")).toContainText("PLATT");
    await expect(lightboxSection).not.toContainText("DENSENET121_CHEXPERT");

    await modelSelect.selectOption("swin_tiny_chexpert");
    await expect(modelSelect).toHaveValue("swin_tiny_chexpert");
    await expect(page.getByTestId("calibration-method-badge")).toContainText("PLATT");
    await expect(lightboxSection).not.toContainText("SWIN_TINY_CHEXPERT");

    // e. OOD & Validation Guards
    const colorPng = createSyntheticColorPngBuffer(128, 128);
    await page.getByTestId("xray-file-input").setInputFiles({
      name: "synthetic_color_ood.png",
      mimeType: "image/png",
      buffer: colorPng,
    });

    const oodAlert = page.getByTestId("ood-warning-alert");
    await expect(oodAlert).toBeVisible();
    await expect(oodAlert).toContainText("COLOR_IMAGE_DETECTED");

    // Non-image file upload via unified header file input should show localized validation error cleanly
    await page.getByTestId("xray-file-input").setInputFiles({
      name: "not_an_xray.txt",
      mimeType: "text/plain",
      buffer: Buffer.from("invalid binary text"),
    });

    await expect(page.getByTestId("upload-validation-error")).toContainText("Nieobsługiwany plik");
    await expect(lightbox).toBeVisible();

    expect(consoleErrors, `Console errors observed: ${consoleErrors.join(" | ")}`).toEqual([]);
    expect(pageErrors, `Uncaught page errors observed: ${pageErrors.join(" | ")}`).toEqual([]);
  });

  test("remains responsive during backend cold start and offline fallback", async ({ page }) => {
    const pageErrors: string[] = [];
    page.on("pageerror", (err) => {
      pageErrors.push(err.message);
    });

    let failBootstrap = true;
    await page.route("**/api/v1/health", async (route) => {
      if (failBootstrap) {
        await new Promise((r) => setTimeout(r, 400));
        await route.abort("connectionrefused");
      } else {
        await route.continue();
      }
    });
    await page.route("**/api/v1/models", async (route) => {
      if (failBootstrap) {
        await new Promise((r) => setTimeout(r, 400));
        await route.abort("connectionrefused");
      } else {
        await route.continue();
      }
    });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/", { waitUntil: "domcontentloaded" });

    // Non-blocking loading strip appears while /api/v1/models is still pending
    await expect(page.getByTestId("backend-loading-banner")).toBeVisible();
    await expect(page.getByTestId("model-select")).toContainText("Ładowanie modeli...");

    // Standby viewport and header dropdowns respond immediately without main-thread lockup
    await expect(page.getByTestId("header-upload-btn")).toBeVisible();
    await page.getByTestId("lang-select").selectOption("en");
    await expect(page.getByTestId("lang-select")).toHaveValue("en");

    const rafDeltaMs = await page.evaluate(
      () =>
        new Promise<number>((resolve) => {
          const start = performance.now();
          requestAnimationFrame(() => resolve(performance.now() - start));
        }),
    );
    expect(rafDeltaMs).toBeLessThan(500);

    // Offline banner surfaces cleanly once initial bootstrap fails, with Retry recovery
    const offlineBanner = page.getByTestId("backend-offline-banner");
    await expect(offlineBanner).toBeVisible();

    failBootstrap = false;
    await page.getByTestId("retry-backend-btn").click();
    await expect(offlineBanner).toBeHidden();
    await expect(page.getByTestId("model-select")).toBeEnabled();
    await expect(page.getByTestId("model-select").locator("option")).toHaveCount(2);
    await expect(page.getByTestId("model-select")).toContainText("Swin-Tiny");
    await expect(page.getByTestId("model-select")).toContainText("DenseNet-121");
    await expect(page.getByTestId("model-select")).not.toContainText("XRV Ref");

    expect(pageErrors, `Uncaught page errors observed: ${pageErrors.join(" | ")}`).toEqual([]);
  });
});
