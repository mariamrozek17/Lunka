"use client";

import { useState, useSyncExternalStore } from "react";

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
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-sm"
    >
      <div className="w-full max-w-lg rounded border border-[#222225] bg-[#111113] p-6">
        <div className="mb-4 border-b border-[#222225] pb-3">
          <p className="font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[#F59E0B]">
            Mandatory Safety &amp; Ethics Gate
          </p>
          <h2 id="consent-modal-title" className="mt-1 text-base font-semibold text-[#F4F4F5]">
            LUNKA · Research &amp; Educational PACS Workstation
          </h2>
        </div>

        <div className="space-y-3 text-xs leading-relaxed text-[#A1A1AA]">
          <p>
            This workstation runs experimental deep neural networks (
            <span className="font-mono text-[#F4F4F5]">DenseNet-121</span>,{" "}
            <span className="font-mono text-[#F4F4F5]">Swin-Tiny ViT</span>, and{" "}
            <span className="font-mono text-[#F4F4F5]">TorchXRayVision</span>) strictly for
            academic thesis demonstration.
          </p>
          <ul className="space-y-2 border border-[#222225] bg-[#09090B] p-3 text-[11px] leading-relaxed">
            <li>
              <strong className="text-[#F4F4F5]">NON-DIAGNOSTIC OUTPUT:</strong> Not a certified
              medical device (not FDA-cleared or EU MDR CE-marked). Never use for clinical triage,
              diagnosis, or patient care.
            </li>
            <li>
              <strong className="text-[#F4F4F5]">NO PROTECTED HEALTH INFORMATION (PHI):</strong>{" "}
              Upload only de-identified radiographs. Images are processed strictly in volatile
              memory and never persisted to disk.
            </li>
            <li>
              <strong className="text-[#F4F4F5]">BOUNDED 5-CLASS SCOPE:</strong> Evaluates only{" "}
              <span className="font-mono text-[#F4F4F5]">
                Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion
              </span>
              .
            </li>
          </ul>
        </div>

        <div className="mt-5 flex justify-end">
          <button
            type="button"
            data-testid="consent-accept-btn"
            onClick={handleAccept}
            className="rounded bg-[#F4F4F5] px-4 py-2 text-xs font-semibold text-[#09090B] transition hover:bg-white focus:outline-none focus:ring-2 focus:ring-[#A1A1AA]"
          >
            Acknowledge &amp; Enter Workstation
          </button>
        </div>
      </div>
    </div>
  );
}
