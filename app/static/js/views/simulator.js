/**
 * app/static/js/views/simulator.js
 * Objectif 1 — Simulateur Multi-Algorithmes temps réel (GMM + HistGB + LogReg).
 */

import { apiPost } from "../api.js";
import { state, showToast } from "../state.js";
import { plotlyLayout, plotlyConfig, getPalette, onThemeChange } from "../theme.js";

let debounceTimer = null;
let lastPrediction = null;

export function initSimulatorView() {
  const ov = state.overview;
  const slidersWrap = document.getElementById("sim-sliders");
  const presetBar = document.getElementById("sim-preset-bar");

  slidersWrap.innerHTML = ov.simulator_sliders
    .map(
      (s) => `
      <div class="slider-item">
        <div class="slider-top">
          <div>
            <div class="slider-name">${s.label}</div>
            <div class="slider-group-tag">${s.group}</div>
          </div>
          <span class="slider-val" id="val-${s.key}">${s.median}</span>
        </div>
        <input
          type="range"
          data-feat="${s.key}"
          min="${s.min}"
          max="${s.max}"
          step="${s.step}"
          value="${s.median}"
        />
      </div>`
    )
    .join("");

  slidersWrap.querySelectorAll('input[type="range"]').forEach((inp) => {
    inp.addEventListener("input", () => {
      const k = inp.dataset.feat;
      const lbl = document.getElementById(`val-${k}`);
      if (lbl) lbl.textContent = Number(inp.value).toFixed(2);
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(runPrediction, 110);
    });
  });

  presetBar.innerHTML = Object.keys(ov.simulator_presets)
    .map((name) => `<button class="btn btn-ghost sim-preset-btn" data-preset="${name}">${name}</button>`)
    .join("");

  presetBar.querySelectorAll(".sim-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = ov.simulator_presets[btn.dataset.preset];
      applyFeatureValues(preset);
      showToast(`Profil chargé : ${btn.dataset.preset}`);
    });
  });

  document.getElementById("sim-reset-btn").addEventListener("click", () => {
    const meds = {};
    ov.simulator_sliders.forEach((s) => (meds[s.key] = s.median));
    applyFeatureValues(meds);
  });

  onThemeChange(() => {
    if (lastPrediction && state.activeView === "simulator") renderRadar(lastPrediction);
  });

  runPrediction();
}

function applyFeatureValues(values) {
  document.querySelectorAll('#sim-sliders input[type="range"]').forEach((inp) => {
    const k = inp.dataset.feat;
    if (values[k] !== undefined) {
      inp.value = values[k];
      const lbl = document.getElementById(`val-${k}`);
      if (lbl) lbl.textContent = Number(values[k]).toFixed(2);
    }
  });
  runPrediction();
}

function collectFeatures() {
  const feats = {};
  document.querySelectorAll('#sim-sliders input[type="range"]').forEach((inp) => {
    feats[inp.dataset.feat] = parseFloat(inp.value);
  });
  return feats;
}

async function runPrediction() {
  try {
    const res = await apiPost("/api/predict/player-role", { features: collectFeatures() });
    lastPrediction = res;
    renderPrediction(res);
  } catch (err) {
    console.error("Erreur prédiction simulateur:", err);
  }
}

function renderPrediction(res) {
  const badge = document.getElementById("sim-hybrid-badge");
  badge.className = res.is_hybrid ? "badge badge-amber" : "badge badge-emerald";
  badge.textContent = res.is_hybrid
    ? `Profil Hybride (H = ${res.entropy})`
    : `Profil Pur (H = ${res.entropy})`;

  document.getElementById("sim-result-header").innerHTML = `
    <div style="display:flex; align-items:center; justify-content:space-between; gap:12px; padding:12px 14px; border-radius:10px; background:var(--bg-surface-2); border:1px solid var(--border-subtle); border-left:3px solid ${res.role_color};">
      <div>
        <div style="font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:600;">
          ${res.macro_position} • PCA (${res.pc1}, ${res.pc2}, ${res.pc3})
        </div>
        <div style="font-family:var(--font-display); font-size:17px; font-weight:800; color:var(--text-primary); margin-top:2px;">
          ${res.role_name}
        </div>
        <div style="font-size:12px; color:var(--text-secondary); margin-top:2px;">
          Rôle secondaire : <strong>${res.role_secondaire_short}</strong> (${res.prob_secondaire}%)
        </div>
      </div>
      <div class="mono" style="font-size:26px; font-weight:800; color:${res.role_color};">${res.prob_principal}%</div>
    </div>
  `;

  document.getElementById("sim-model-votes").innerHTML = (res.model_votes || [])
    .map(
      (v) => `
      <div class="vote-card ${v.is_winner ? "winner" : ""}">
        <div class="vote-model">${v.model}</div>
        <div class="vote-role">${v.role_short}</div>
        <div class="vote-meta">
          <span class="mono" style="font-weight:700; color:var(--accent-primary);">${v.confidence_pct}%</span>
          <span>${v.cv_metric}</span>
        </div>
      </div>`
    )
    .join("");

  document.getElementById("sim-prob-bars").innerHTML = res.probabilities
    .slice(0, 6)
    .map(
      (p) => `
      <div class="prob-row">
        <span class="prob-label">${p.role_short}</span>
        <div class="prob-track"><div class="prob-fill" style="width:${p.prob_pct}%; background:${p.color};"></div></div>
        <span class="prob-pct">${p.prob_pct}%</span>
      </div>`
    )
    .join("");

  renderRadar(res);

  document.getElementById("sim-similar-box").innerHTML = `
    <div style="font-size:11.5px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:var(--text-muted); margin-bottom:6px;">
      Sosies Statistiques les Plus Proches (PCA 7D)
    </div>
    <div style="display:flex; flex-wrap:wrap; gap:6px;">
      ${res.similar_players
        .map(
          (p) =>
            `<span class="badge badge-neutral">${p.player} <span style="opacity:0.7;">(${p.squad} ${p.season_label})</span> <strong class="mono" style="color:var(--accent-emerald);">${p.similarity_pct}%</strong></span>`
        )
        .join("")}
    </div>
  `;
}

function renderRadar(res) {
  const pal = getPalette();
  const labels = [...res.radar.labels, res.radar.labels[0]];
  const vals = [...res.radar.z_values, res.radar.z_values[0]];

  Plotly.react(
    "sim-radar-plot",
    [
      {
        type: "scatterpolar",
        r: vals,
        theta: labels,
        fill: "toself",
        fillcolor: "rgba(59,130,246,0.18)",
        line: { color: res.role_color || pal.accent, width: 2.2 },
        marker: { size: 4 },
      },
    ],
    plotlyLayout({
      margin: { t: 24, b: 24, l: 40, r: 40 },
      polar: {
        bgcolor: "rgba(0,0,0,0)",
        radialaxis: { visible: true, range: [-2.2, 3.0], gridcolor: pal.grid, tickfont: { size: 9 } },
        angularaxis: { gridcolor: pal.grid, tickfont: { size: 10, color: pal.text } },
      },
      showlegend: false,
    }),
    plotlyConfig({ displayModeBar: false })
  );
}
