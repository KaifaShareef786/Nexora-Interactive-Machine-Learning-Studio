import React, { createContext, useContext, useEffect, useState } from 'react';
import type { ResolvedTheme } from '../lib/plotlyTheme';

interface ThemeContextValue {
  resolvedTheme: ResolvedTheme;
  highContrast: boolean;
  toggleHighContrast: () => void;
}

const ThemeContext = createContext<ThemeContextValue>({
  resolvedTheme: 'dark',
  highContrast: false,
  toggleHighContrast: () => {},
});

const STORAGE_KEY = 'nexora_theme_hc_v1';

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [highContrast, setHighContrast] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(STORAGE_KEY) === 'true';
    } catch {
      return false;
    }
  });

  const resolvedTheme: ResolvedTheme = highContrast ? 'high-contrast' : 'dark';

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', resolvedTheme);
    try {
      window.localStorage.setItem(STORAGE_KEY, String(highContrast));
    } catch {
      // ignore storage quota errors
    }
  }, [highContrast, resolvedTheme]);

  return (
    <ThemeContext.Provider
      value={{
        resolvedTheme,
        highContrast,
        toggleHighContrast: () => setHighContrast((prev) => !prev),
      }}
    >
      {children}
    </ThemeContext.Provider>
  );
};

export function useTheme(): ThemeContextValue {
  return useContext(ThemeContext);
}
