import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

export type ThemeMode = "light" | "dark";

export interface PlotPalette {
  paper: string;
  plot: string;
  text: string;
  muted: string;
  grid: string;
  zero: string;
  blue: string;
  emerald: string;
  amber: string;
  rose: string;
  pitchClear: number;
  grassA: string;
  grassB: string;
}

const PALETTES: Record<ThemeMode, PlotPalette> = {
  light: {
    paper: "rgba(0,0,0,0)",
    plot: "rgba(241,244,249,0.55)",
    text: "#0f172a",
    muted: "#475569",
    grid: "rgba(15,23,42,0.09)",
    zero: "rgba(15,23,42,0.22)",
    blue: "#1e3a8a",
    emerald: "#047857",
    amber: "#b45309",
    rose: "#be123c",
    pitchClear: 0xeef2f7,
    grassA: "#1b6e4a",
    grassB: "#165c3e",
  },
  dark: {
    paper: "rgba(0,0,0,0)",
    plot: "rgba(15,23,42,0.45)",
    text: "#f1f5f9",
    muted: "#94a3b8",
    grid: "rgba(148,163,184,0.14)",
    zero: "rgba(148,163,184,0.28)",
    blue: "#60a5fa",
    emerald: "#34d399",
    amber: "#fbbf24",
    rose: "#fb7185",
    pitchClear: 0x0c1424,
    grassA: "#114d36",
    grassB: "#0d3f2c",
  },
};

interface ThemeCtxValue {
  theme: ThemeMode;
  palette: PlotPalette;
  toggleTheme: () => void;
}

const ThemeContext = createContext<ThemeCtxValue>({
  theme: "light",
  palette: PALETTES.light,
  toggleTheme: () => {},
});

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem("tactiscope_academic_theme");
    return saved === "dark" ? "dark" : "light";
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("tactiscope_academic_theme", theme);
  }, [theme]);

  const toggleTheme = () => setTheme((prev) => (prev === "light" ? "dark" : "light"));

  return (
    <ThemeContext.Provider value={{ theme, palette: PALETTES[theme], toggleTheme }}>
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme() {
  return useContext(ThemeContext);
}
