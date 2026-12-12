import type { Metadata } from "next";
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
        {children}
      </body>
    </html>
  );
}
