import type { Metadata } from "next";
import { DisclaimerBanner } from "@/components/DisclaimerBanner";
import { DisclaimerProvider } from "@/components/DisclaimerContext";
import "./globals.css";

export const metadata: Metadata = {
  title: "Lunka — Chest X-Ray Neural Network Research Workspace",
  description:
    "Research and educational web application supporting chest radiograph analysis with calibrated CNN/ViT models and Grad-CAM++ explainability.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="dark h-full antialiased">
      <body className="min-h-full flex flex-col bg-[#0B1120] text-slate-100 font-sans">
        <DisclaimerProvider>
          <DisclaimerBanner />
          <div className="flex-1 flex flex-col">{children}</div>
          <footer
            data-testid="research-legal-footer"
            className="border-t border-slate-800/80 bg-[#080D19] px-4 py-3 text-center text-[11px] text-slate-400"
          >
            <div className="mx-auto max-w-7xl">
              Lunka Neural Network Radiology Workspace · Strictly for Academic Research &amp;
              Educational Demonstration · Not a Certified Medical Diagnostic Device · Zero Disk
              Persistence of Uploaded Radiographs
            </div>
          </footer>
        </DisclaimerProvider>
      </body>
    </html>
  );
}
