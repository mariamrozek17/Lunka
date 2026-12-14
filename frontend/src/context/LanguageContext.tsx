"use client";

import React, { createContext, useCallback, useContext, useEffect, useMemo, useSyncExternalStore } from "react";
import { UI_COPY, type Locale } from "@/lib/i18n";

const LANG_STORAGE_KEY = "lunka_lang_v1";
const LANG_CHANGE_EVENT = "lunka-lang-change";

function subscribeLocale(callback: () => void): () => void {
  const onStorage = (event: StorageEvent) => {
    if (event.key === null || event.key === LANG_STORAGE_KEY) {
      callback();
    }
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(LANG_CHANGE_EVENT, callback);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(LANG_CHANGE_EVENT, callback);
  };
}

function getClientLocaleSnapshot(): Locale {
  try {
    return window.localStorage.getItem(LANG_STORAGE_KEY) === "en" ? "en" : "pl";
  } catch {
    return "pl";
  }
}

function getServerLocaleSnapshot(): Locale {
  return "pl";
}

interface LanguageContextValue {
  locale: Locale;
  setLocale: (next: Locale) => void;
  t: (typeof UI_COPY)[Locale];
}

const LanguageContext = createContext<LanguageContextValue>({
  locale: "pl",
  setLocale: () => undefined,
  t: UI_COPY.pl,
});

export function LanguageProvider({ children }: { children: React.ReactNode }) {
  const locale = useSyncExternalStore(
    subscribeLocale,
    getClientLocaleSnapshot,
    getServerLocaleSnapshot,
  );

  useEffect(() => {
    document.documentElement.lang = locale;
  }, [locale]);

  const setLocale = useCallback((next: Locale) => {
    try {
      window.localStorage.setItem(LANG_STORAGE_KEY, next);
    } catch {
      // Ignore storage access errors in restricted contexts
    }
    window.dispatchEvent(new Event(LANG_CHANGE_EVENT));
  }, []);

  const value = useMemo(
    () => ({
      locale,
      setLocale,
      t: UI_COPY[locale],
    }),
    [locale, setLocale],
  );

  return <LanguageContext.Provider value={value}>{children}</LanguageContext.Provider>;
}

export function useLanguage(): LanguageContextValue {
  return useContext(LanguageContext);
}
