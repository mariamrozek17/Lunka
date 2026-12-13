"use client";

import React, { createContext, useContext, useState } from "react";
import { STATIC_FALLBACK_DISCLAIMER } from "@/lib/api";
import type { Disclaimer } from "@/types/analysis";

interface DisclaimerContextValue {
  disclaimer: Disclaimer;
  setDisclaimer: (next: Disclaimer) => void;
}

const DisclaimerContext = createContext<DisclaimerContextValue>({
  disclaimer: STATIC_FALLBACK_DISCLAIMER,
  setDisclaimer: () => undefined,
});

export function DisclaimerProvider({ children }: { children: React.ReactNode }) {
  const [disclaimer, setDisclaimer] = useState<Disclaimer>(STATIC_FALLBACK_DISCLAIMER);
  return (
    <DisclaimerContext.Provider value={{ disclaimer, setDisclaimer }}>
      {children}
    </DisclaimerContext.Provider>
  );
}

export function useDisclaimer(): DisclaimerContextValue {
  return useContext(DisclaimerContext);
}
