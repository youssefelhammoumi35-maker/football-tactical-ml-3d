/**
 * app/static/js/theme.js
 * Gestionnaire de thème synchronisé entre CSS, Plotly WebGL et Three.js.
 */

import { state } from "./state.js";

const PLOT_PALETTES = {
  executive: {
    paper: "rgba(0,0,0,0)",
    plot: "rgba(15,23,42,0.35)",
    text: "#e2e8f0",
    muted: "#94a3b8",
    grid: "rgba(148,163,184,0.14)",
    zero: "rgba(148,163,184,0.28)",
    accent: "#3b82f6",
    accent2: "#10b981",
    accent3: "#f59e0b",
    pitchClear: 0x0a101c,
    grassA: "#114d36",
    grassB: "#0d3f2c",
    lineColor: 0xe2e8f0,
  },
  light: {
    paper: "rgba(0,0,0,0)",
    plot: "rgba(241,245,249,0.7)",
    text: "#0f172a",
    muted: "#475569",
    grid: "rgba(15,23,42,0.10)",
    zero: "rgba(15,23,42,0.24)",
    accent: "#1d4ed8",
    accent2: "#059669",
    accent3: "#d97706",
    pitchClear: 0xe8eef6,
    grassA: "#1b6e4a",
    grassB: "#165c3e",
    lineColor: 0xffffff,
  },
  pitch: {
    paper: "rgba(0,0,0,0)",
    plot: "rgba(10,22,18,0.45)",
    text: "#ecfdf5",
    muted: "#94b8aa",
    grid: "rgba(52,211,153,0.14)",
    zero: "rgba(52,211,153,0.28)",
    accent: "#10b981",
    accent2: "#34d399",
    accent3: "#eab308",
    pitchClear: 0x081510,
    grassA: "#0f5c3a",
    grassB: "#0b4b2f",
    lineColor: 0xd1fae5,
  },
};

const listeners = new Set();

export function getPalette() {
  return PLOT_PALETTES[state.theme] || PLOT_PALETTES.executive;
}

export function plotlyLayout(extra = {}) {
  const pal = getPalette();
  return {
    paper_bgcolor: pal.paper,
    plot_bgcolor: pal.plot,
    font: { family: "Inter, sans-serif", color: pal.text, size: 11.5 },
    margin: { t: 28, r: 18, b: 42, l: 48 },
    xaxis: { gridcolor: pal.grid, zerolinecolor: pal.zero },
    yaxis: { gridcolor: pal.grid, zerolinecolor: pal.zero },
    ...extra,
  };
}

export function plotlyConfig(extra = {}) {
  return { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"], ...extra };
}

export function onThemeChange(fn) {
  listeners.add(fn);
}

export function applyTheme(themeId) {
  const valid = PLOT_PALETTES[themeId] ? themeId : "executive";
  state.theme = valid;
  document.documentElement.setAttribute("data-theme", valid);
  localStorage.setItem("tactiscope_theme", valid);

  document.querySelectorAll(".theme-seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.themeId === valid);
  });

  listeners.forEach((fn) => fn(valid, getPalette()));
}
