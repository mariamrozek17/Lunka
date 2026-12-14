"use client";

import { useState, useSyncExternalStore } from "react";
import { useLanguage } from "@/context/LanguageContext";

const CONSENT_STORAGE_KEY = "lunka_consent_v1";
const emptySubscribe = () => () => undefined;

interface DisclaimerConsentModalProps {
  onConsentAccepted?: () => void;
}

export function DisclaimerConsentModal({ onConsentAccepted }: DisclaimerConsentModalProps) {
  const { t } = useLanguage();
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
            {t.consentAriaTitle}
          </p>
          <h2 id="consent-modal-title" className="mt-1 text-base font-semibold text-[#F4F4F5]">
            {t.consentHeading}
          </h2>
        </div>

        <div className="space-y-3 text-xs leading-relaxed text-[#A1A1AA]">
          <p>
            {t.consentIntroLead}
            <span className="font-mono text-[#F4F4F5]">DenseNet-121</span>,{" "}
            <span className="font-mono text-[#F4F4F5]">Swin-Tiny ViT</span>,{" "}
            <span className="font-mono text-[#F4F4F5]">TorchXRayVision</span>
            {t.consentIntroTail}
          </p>
          <ul className="space-y-2 border border-[#222225] bg-[#09090B] p-3 text-[11px] leading-relaxed">
            <li>
              <strong className="text-[#F4F4F5]">{t.consentBullet1Title}</strong>{" "}
              {t.consentBullet1Body}
            </li>
            <li>
              <strong className="text-[#F4F4F5]">{t.consentBullet2Title}</strong>{" "}
              {t.consentBullet2Body}
            </li>
            <li>
              <strong className="text-[#F4F4F5]">{t.consentBullet3Title}</strong>{" "}
              {t.consentBullet3Body}
              <span className="font-mono text-[#F4F4F5]">{t.consentPathologyList}</span>.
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
            {t.consentAccept}
          </button>
        </div>
      </div>
    </div>
  );
}
