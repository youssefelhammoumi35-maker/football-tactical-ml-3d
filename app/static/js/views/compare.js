/**
 * app/static/js/views/compare.js
 * Objectif 1 — Comparateur Tactique Radar (Face-à-Face de 2 Joueurs Réels).
 */

import { apiGet } from "../api.js";
import { state } from "../state.js";
import { plotlyLayout, plotlyConfig, getPalette, onThemeChange } from "../theme.js";

let lastCompareData = null;

export async function initCompareView() {
  bindSearch("cmp-search-a", "cmp-results-a", "A");
  bindSearch("cmp-search-b", "cmp-results-b", "B");

  document.querySelectorAll(".cmp-preset").forEach((btn) => {
    btn.addEventListener("click", () => loadPresetPair(btn.dataset.a, btn.dataset.b));
  });

  onThemeChange(() => {
    if (lastCompareData && state.activeView === "compare") renderCompare(lastCompareData);
  });

  await loadPresetPair("Kylian Mbappé", "Lamine Yamal");
}

function bindSearch(inputId, resultsId, slot) {
  const input = document.getElementById(inputId);
  const box = document.getElementById(resultsId);
  let timer = null;

  input.addEventListener("input", () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (q.length < 2) {
      box.classList.remove("open");
      return;
    }
    timer = setTimeout(async () => {
      const res = await apiGet(`/api/players?search=${encodeURIComponent(q)}&limit=12`);
      if (!res.players.length) {
        box.innerHTML = `<div class="search-option" style="color:var(--text-muted);">Aucun joueur trouvé</div>`;
      } else {
        box.innerHTML = res.players
          .map(
            (p) => `
            <div class="search-option" data-idx="${p.idx}" data-label="${p.player} (${p.squad} ${p.season_label})">
              <span><strong>${p.player}</strong> <span style="color:var(--text-muted);">• ${p.squad} ${p.season_label}</span></span>
              <span class="badge badge-neutral">${p.role_short}</span>
            </div>`
          )
          .join("");
        box.querySelectorAll(".search-option[data-idx]").forEach((opt) => {
          opt.addEventListener("click", () => {
            input.value = opt.dataset.label;
            box.classList.remove("open");
            if (slot === "A") state.compareIdxA = Number(opt.dataset.idx);
            else state.compareIdxB = Number(opt.dataset.idx);
            if (state.compareIdxA !== null && state.compareIdxB !== null) runCompare();
          });
        });
      }
      box.classList.add("open");
    }, 180);
  });

  document.addEventListener("click", (e) => {
    if (!box.contains(e.target) && e.target !== input) box.classList.remove("open");
  });
}

async function loadPresetPair(nameA, nameB) {
  const [resA, resB] = await Promise.all([
    apiGet(`/api/players?search=${encodeURIComponent(nameA)}&limit=5`),
    apiGet(`/api/players?search=${encodeURIComponent(nameB)}&limit=5`),
  ]);
  const pickLatest = (arr) => arr.sort((x, y) => y.season - x.season)[0];
  const a = pickLatest(resA.players);
  const b = pickLatest(resB.players);
  if (!a || !b) return;

  state.compareIdxA = a.idx;
  state.compareIdxB = b.idx;
  document.getElementById("cmp-search-a").value = `${a.player} (${a.squad} ${a.season_label})`;
  document.getElementById("cmp-search-b").value = `${b.player} (${b.squad} ${b.season_label})`;
  await runCompare();
}

async function runCompare() {
  const data = await apiGet(`/api/compare?idx_a=${state.compareIdxA}&idx_b=${state.compareIdxB}`);
  lastCompareData = data;
  renderCompare(data);
}

function renderCompare(data) {
  const pal = getPalette();
  const a = data.player_a;
  const b = data.player_b;
  const labels = [...a.radar.labels, a.radar.labels[0]];

  Plotly.react(
    "compare-radar-plot",
    [
      {
        type: "scatterpolar",
        name: `${a.player} (${a.season_label})`,
        r: [...a.radar.z_values, a.radar.z_values[0]],
        theta: labels,
        fill: "toself",
        fillcolor: "rgba(59,130,246,0.18)",
        line: { color: "#3b82f6", width: 2.4 },
      },
      {
        type: "scatterpolar",
        name: `${b.player} (${b.season_label})`,
        r: [...b.radar.z_values, b.radar.z_values[0]],
        theta: labels,
        fill: "toself",
        fillcolor: "rgba(245,158,11,0.18)",
        line: { color: "#f59e0b", width: 2.4 },
      },
    ],
    plotlyLayout({
      margin: { t: 30, b: 36, l: 48, r: 48 },
      legend: { orientation: "h", y: -0.14, font: { color: pal.text } },
      polar: {
        bgcolor: "rgba(0,0,0,0)",
        radialaxis: { visible: true, range: [-2.2, 3.2], gridcolor: pal.grid },
        angularaxis: { gridcolor: pal.grid, tickfont: { size: 10.5, color: pal.text } },
      },
    }),
    plotlyConfig()
  );

  document.getElementById("compare-summary-badges").innerHTML = [
    { p: a, color: "#3b82f6", tag: "Joueur A" },
    { p: b, color: "#f59e0b", tag: "Joueur B" },
  ]
    .map(
      ({ p, color, tag }) => `
      <div style="padding:10px 12px; border-radius:10px; background:var(--bg-surface-2); border:1px solid var(--border-subtle); border-left:3px solid ${color};">
        <div style="font-size:10.5px; font-weight:700; text-transform:uppercase; color:${color};">${tag} • ${p.season_label}</div>
        <div style="font-weight:700; font-size:14px; margin-top:2px;">${p.player}</div>
        <div style="font-size:11.5px; color:var(--text-secondary);">${p.squad} • ${p.role_short} (${p.prob_principal}%)</div>
        <div class="mono" style="font-size:11.5px; color:var(--accent-emerald); margin-top:3px;">${p.market_value_m !== null ? `${p.market_value_m} M€` : "Valeur N/A"}</div>
      </div>`
    )
    .join("");

  document.getElementById("compare-table-wrap").innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Métrique (Per 90)</th>
          <th style="text-align:right;">${a.player}</th>
          <th style="text-align:right;">${b.player}</th>
          <th style="text-align:right;">Écart (ΔZ)</th>
        </tr>
      </thead>
      <tbody>
        ${data.deltas
          .map((d) => {
            const c = d.diff_z >= 0 ? "#3b82f6" : "#f59e0b";
            return `
            <tr>
              <td>${d.label}</td>
              <td class="mono" style="text-align:right;">${d.a_raw}</td>
              <td class="mono" style="text-align:right;">${d.b_raw}</td>
              <td class="mono" style="text-align:right; font-weight:700; color:${c};">${d.diff_z > 0 ? "+" : ""}${d.diff_z}σ</td>
            </tr>`;
          })
          .join("")}
      </tbody>
    </table>
  `;
}
