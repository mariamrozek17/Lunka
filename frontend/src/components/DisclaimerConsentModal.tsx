"use client";

import { useState, useSyncExternalStore } from "react";
import { AlertTriangle, CheckCircle2 } from "lucide-react";

const CONSENT_STORAGE_KEY = "lunka_consent_v1";
const emptySubscribe = () => () => undefined;

interface DisclaimerConsentModalProps {
  onConsentAccepted?: () => void;
}

export function DisclaimerConsentModal({ onConsentAccepted }: DisclaimerConsentModalProps) {
  const hydrated = useSyncExternalStore(
    emptySubscribe,
    () => true,
    () => false,
  );
  const [acceptedThisRender, setAcceptedThisRender] = useState(false);

  if (!hydrated) {
    return null;
  }

  const storedAccepted =
    acceptedThisRender || window.sessionStorage.getItem(CONSENT_STORAGE_KEY) === "accepted";

  if (storedAccepted) {
    return null;
  }

  const handleAccept = () => {
    window.sessionStorage.setItem(CONSENT_STORAGE_KEY, "accepted");
    setAcceptedThisRender(true);
    onConsentAccepted?.();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="consent-modal-title"
      data-testid="disclaimer-consent-modal"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/85 p-4 backdrop-blur-sm"
    >
      <div className="w-full max-w-lg rounded-2xl border border-slate-700 bg-[#111827] p-6 shadow-2xl">
        <div className="mb-4 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-500/15 text-amber-400">
            <AlertTriangle className="h-5 w-5" />
          </div>
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-amber-400">
              Mandatory Safety &amp; Ethics Gate
            </p>
            <h2 id="consent-modal-title" className="text-lg font-semibold text-slate-100">
              Research &amp; Educational Workspace Only
            </h2>
          </div>
        </div>

        <div className="space-y-3 text-sm leading-relaxed text-slate-300">
          <p>
            This application demonstrates experimental deep neural networks (
            <span className="font-mono text-xs text-slate-200">DenseNet-121</span>,{" "}
            <span className="font-mono text-xs text-slate-200">Swin-Tiny ViT</span>, and{" "}
            <span className="font-mono text-xs text-slate-200">TorchXRayVision</span>) for
            academic thesis research.
          </p>
          <ul className="list-disc space-y-2 pl-5 text-xs text-slate-300">
            <li>
              <strong>Non-Diagnostic Output:</strong> This tool is <strong>not</strong> a
              certified medical device (not FDA-cleared or EU MDR CE-marked) and must never be
              used for clinical diagnosis, triage, or patient treatment decisions.
            </li>
            <li>
              <strong>No Protected Health Information (PHI):</strong> Upload only de-identified
              research radiographs. Uploaded images are analyzed strictly in volatile memory and
              are never persisted to disk.
            </li>
            <li>
              <strong>Bounded 5-Pathology Scope:</strong> Predictions evaluate only{" "}
              <em>Atelectasis, Cardiomegaly, Consolidation, Edema,</em> and{" "}
              <em>Pleural Effusion</em>.
            </li>
          </ul>
        </div>

        <div className="mt-6 flex justify-end">
          <button
            type="button"
            data-testid="consent-accept-btn"
            onClick={handleAccept}
            className="inline-flex items-center gap-2 rounded-xl bg-sky-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-400"
          >
            <CheckCircle2 className="h-4 w-4" />
            I Understand — Enter Research Workspace
          </button>
        </div>
      </div>
    </div>
  );
}
