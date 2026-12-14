import zlib from "node:zlib";
import { expect, test } from "@playwright/test";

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

    // a. Safety & Consent: modal blocks workspace until acknowledged; banner stays persistent
    const banner = page.getByTestId("disclaimer-banner");
    await expect(banner).toBeVisible();
    await expect(banner).toContainText("RESEARCH AND EDUCATIONAL ONLY");
    await expect(banner.locator("button")).toHaveCount(0);

    const consentModal = page.getByTestId("disclaimer-consent-modal");
    await expect(consentModal).toBeVisible();
    await page.getByTestId("consent-accept-btn").click();
    await expect(consentModal).toBeHidden();

    const storedConsent = await page.evaluate(() => window.sessionStorage.getItem("lunka_consent_v1"));
    expect(storedConsent).toBe("accepted");

    // Verify all 3 models loaded before running analysis
    await expect(page.getByTestId("model-tab-swin_tiny_chexpert")).toBeEnabled();
    await expect(page.getByTestId("model-tab-densenet121_chexpert")).toBeEnabled();
    await expect(page.getByTestId("model-tab-xrv_densenet121_chex")).toBeEnabled();

    // b. Radiograph & Grad-CAM++ Rendering: Effusion preset -> 512x512 non-black PNGs + zero scroll
    let analyzeCalls = 0;
    page.on("request", (req) => {
      if (req.url().includes("/api/v1/analyze") && req.method() === "POST") {
        analyzeCalls += 1;
      }
    });

    await page.getByTestId("sample-preset-effusion").click();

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

    // Verify Findings Matrix & Structured Readout rendered
    await expect(page.getByTestId("confidence-chart-panel")).toBeVisible();
    await expect(page.locator('[data-testid^="finding-row-"]')).toHaveCount(5);
    await expect(page.getByTestId("description-panel")).toBeVisible();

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

    // Press G to toggle 6-Zone Grid SVG + verify dark text backdrop pills exist
    await page.keyboard.press("g");
    const zoneGrid = page.getByTestId("anatomical-zone-grid");
    await expect(zoneGrid).toBeVisible();
    await expect(zoneGrid.locator("text")).toHaveCount(7);
    expect(analyzeCalls).toBe(callsBeforeClientControls);

    // Click Consolidation row (or press hotkey 4) to trigger lazy explain_classes="all" upgrade
    await page.getByTestId("finding-row-Consolidation").click();
    await expect(page.getByTestId("anatomical-zone-summary")).toContainText("TARGET: CONSOLIDATION");
    await expect(page.getByTestId("anatomical-zone-summary")).toContainText("PEAK (");

    // Press key 4 to verify hotkey row selection updates active target cleanly
    const fourthRowText = await page.locator('[data-testid^="finding-row-"]').nth(3).textContent();
    await page.keyboard.press("4");
    const summaryTextAfterKey4 = await page.getByTestId("anatomical-zone-summary").textContent();
    expect(summaryTextAfterKey4).toContain("PEAK (");
    if (fourthRowText?.includes("Edema")) {
      expect(summaryTextAfterKey4).toContain("TARGET: EDEMA");
    }

    // d. Backbone Switching (including rapid consecutive switch race test)
    await page.getByTestId("model-tab-densenet121_chexpert").click();
    await page.getByTestId("model-tab-xrv_densenet121_chex").click();
    await expect(page.getByTestId("calibration-method-badge")).toContainText("RAW SIGMOID");
    await expect(page.locator("section[aria-label='Radiograph and Grad-CAM++ PACS Lightbox']")).toContainText(
      "XRV_DENSENET121_CHEX",
    );

    await page.getByTestId("model-tab-swin_tiny_chexpert").click();
    await expect(page.getByTestId("calibration-method-badge")).toContainText("PLATT");
    await expect(page.locator("section[aria-label='Radiograph and Grad-CAM++ PACS Lightbox']")).toContainText(
      "SWIN_TINY_CHEXPERT",
    );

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

    // Non-image file upload via lightbox replace-file-input should show validation error cleanly
    await page.getByTestId("replace-file-input").setInputFiles({
      name: "not_an_xray.txt",
      mimeType: "text/plain",
      buffer: Buffer.from("invalid binary text"),
    });

    await expect(page.getByRole("alert").filter({ hasText: "Unsupported file" })).toBeVisible();
    await expect(banner).toBeVisible();
    await expect(lightbox).toBeVisible();

    expect(consoleErrors, `Console errors observed: ${consoleErrors.join(" | ")}`).toEqual([]);
    expect(pageErrors, `Uncaught page errors observed: ${pageErrors.join(" | ")}`).toEqual([]);
  });
});
