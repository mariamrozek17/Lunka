import type { Metadata } from "next";
import { DisclaimerProvider } from "@/components/DisclaimerContext";
import { LanguageProvider } from "@/context/LanguageContext";
import "./globals.css";

export const metadata: Metadata = {
  title: "LUNKA — Chest X-Ray Neural Network PACS Workstation",
  description:
    "Research and educational PACS workstation supporting chest radiograph analysis with calibrated CNN/ViT models and Grad-CAM++ explainability.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="pl" className="dark h-full antialiased" suppressHydrationWarning>
      <body className="min-h-screen lg:h-screen lg:overflow-hidden flex flex-col bg-[#09090B] text-[#F4F4F5] font-sans selection:bg-amber-500/25 selection:text-[#F4F4F5]">
        <LanguageProvider>
          <DisclaimerProvider>
            <div className="flex-1 min-h-0 flex flex-col">{children}</div>
          </DisclaimerProvider>
        </LanguageProvider>
      </body>
    </html>
  );
}
