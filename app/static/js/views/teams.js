/**
 * app/static/js/views/teams.js
 * Objectif 2 — Cube Tactique 3D des Équipes, Trajectoires 2017–2026 & Benchmark 5 Algorithmes.
 */

import { apiGet } from "../api.js";
import { state } from "../state.js";
import { plotlyLayout, plotlyConfig, getPalette, onThemeChange } from "../theme.js";

let lastTeams = [];
let lastTrajs = [];

export async function initTeamsView() {
  const ov = state.overview;
  fillSelect("team-comp", [{ v: "ALL", t: "Tous championnats" }, ...ov.comps.map((c) => ({ v: c, t: c }))]);
  fillSelect("team-season", [
    { v: "0", t: "Toutes saisons (9)" },
    ...ov.seasons.map((s) => ({ v: String(s.Season), t: s.Season_Label })),
  ]);
  fillSelect("team-style", [
    { v: "-1", t: "Toutes philosophies (5)" },
    ...ov.styles.map((s) => ({ v: String(s.style_id), t: s.short })),
  ]);

  document.getElementById("team-season").value = String(ov.seasons[0]?.Season || 2526);

  const clubOpts = ov.squads.map((q) => ({ v: q, t: q }));
  ["traj-club-1", "traj-club-2", "traj-club-3"].forEach((id) => fillSelect(id, clubOpts));
  setDefaultClub("traj-club-1", "Manchester City");
  setDefaultClub("traj-club-2", "Paris S-G");
  setDefaultClub("traj-club-3", "Arsenal");

  document.getElementById("team-apply-btn").addEventListener("click", loadTeamsCube);
  ["traj-club-1", "traj-club-2", "traj-club-3"].forEach((id) => {
    document.getElementById(id).addEventListener("change", loadTrajectories);
  });

  onThemeChange(() => {
    if (state.activeView === "teams") {
      if (lastTeams.length) renderTeamsCube(lastTeams);
      if (lastTrajs.length) renderTrajectories(lastTrajs);
    }
  });

  renderAlgoTable();
  await Promise.all([loadTeamsCube(), loadTrajectories()]);
}

function fillSelect(id, opts) {
  const el = document.getElementById(id);
  if (el) el.innerHTML = opts.map((o) => `<option value="${o.v}">${o.t}</option>`).join("");
}

function setDefaultClub(id, target) {
  const el = document.getElementById(id);
  if (!el) return;
  const found = Array.from(el.options).find((o) => o.value === target);
  if (found) el.value = target;
}

async function loadTeamsCube() {
  const params = new URLSearchParams({
    comp: document.getElementById("team-comp").value,
    season: document.getElementById("team-season").value,
    style_id: document.getElementById("team-style").value,
  });
  const res = await apiGet(`/api/teams?${params.toString()}`);
  lastTeams = res.teams;
  renderTeamsCube(res.teams);
}

function renderTeamsCube(teams) {
  const pal = getPalette();
  const byStyle = new Map();
  teams.forEach((t) => {
    if (!byStyle.has(t.style_id)) byStyle.set(t.style_id, []);
    byStyle.get(t.style_id).push(t);
  });

  const traces = [];
  state.overview.styles.forEach((st) => {
    const grp = byStyle.get(st.style_id) || [];
    if (!grp.length) return;
    traces.push({
      type: "scatter3d",
      mode: "markers",
      name: st.short,
      x: grp.map((t) => t.possession),
      y: grp.map((t) => t.pressing_haut),
      z: grp.map((t) => t.verticalite),
      text: grp.map(
        (t) =>
          `<b>${t.squad}</b> (${t.season_label} • ${t.comp})<br>${t.style_name}<br>Possession: ${t.possession} | Pressing: ${t.pressing_haut} | Verticalité: ${t.verticalite}`
      ),
      hoverinfo: "text",
      marker: { size: 6.2, color: st.color, opacity: 0.88 },
    });
  });

  Plotly.react(
    "teams-cube-plot",
    traces,
    plotlyLayout({
      margin: { t: 10, b: 10, l: 10, r: 10 },
      legend: { orientation: "h", y: -0.02, font: { size: 10.5, color: pal.text } },
      scene: {
        bgcolor: "rgba(0,0,0,0)",
        xaxis: { title: "Possession (Z)", gridcolor: pal.grid, color: pal.muted },
        yaxis: { title: "Pressing Haut (Z)", gridcolor: pal.grid, color: pal.muted },
        zaxis: { title: "Verticalité (Z)", gridcolor: pal.grid, color: pal.muted },
      },
    }),
    plotlyConfig()
  );
}

async function loadTrajectories() {
  const clubs = [
    document.getElementById("traj-club-1").value,
    document.getElementById("traj-club-2").value,
    document.getElementById("traj-club-3").value,
  ];
  const unique = [...new Set(clubs.filter(Boolean))];
  const res = await Promise.all(unique.map((c) => apiGet(`/api/teams/trajectory/${encodeURIComponent(c)}`, { useCache: true })));
  lastTrajs = res;
  renderTrajectories(res);
}

function renderTrajectories(trajs) {
  const pal = getPalette();
  const colors = ["#3b82f6", "#10b981", "#f59e0b"];
  const traces = [];

  trajs.forEach((tr, idx) => {
    const col = colors[idx % colors.length];
    traces.push({
      type: "scatter",
      mode: "lines+markers",
      name: `${tr.squad} (Possession)`,
      x: tr.seasons.map((s) => s.season_label),
      y: tr.seasons.map((s) => s.possession),
      line: { color: col, width: 2.6 },
      marker: { size: 7 },
    });
    traces.push({
      type: "scatter",
      mode: "lines+markers",
      name: `${tr.squad} (Pressing)`,
      x: tr.seasons.map((s) => s.season_label),
      y: tr.seasons.map((s) => s.pressing_haut),
      line: { color: col, width: 1.8, dash: "dot" },
      marker: { size: 5, symbol: "diamond" },
    });
  });

  Plotly.react(
    "teams-traj-plot",
    traces,
    plotlyLayout({
      margin: { t: 18, b: 64, l: 46, r: 16 },
      yaxis: { title: "Indice Tactique (Z-score)", gridcolor: pal.grid, zerolinecolor: pal.zero },
      xaxis: { gridcolor: pal.grid },
      legend: { orientation: "h", y: -0.22, font: { size: 10.5, color: pal.text } },
    }),
    plotlyConfig()
  );
}

function renderAlgoTable() {
  const bench = state.metrics?.team_styles?.algorithm_benchmark || [];
  const wrap = document.getElementById("teams-algo-inline-table");
  if (!wrap || !bench.length) return;

  wrap.innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Algorithme (K = 5)</th>
          <th style="text-align:right;">Silhouette (↑)</th>
          <th style="text-align:right;">Davies-Bouldin (↓)</th>
          <th style="text-align:right;">Calinski-Harabasz (↑)</th>
          <th style="text-align:right;">Stabilité ARI (↑)</th>
          <th style="text-align:right;">Score Global (/100)</th>
        </tr>
      </thead>
      <tbody>
        ${bench
          .map(
            (r, i) => `
          <tr class="${i === 0 ? "row-highlight" : ""}">
            <td><strong>${r.algorithm}</strong> ${i === 0 ? '<span class="badge badge-emerald" style="margin-left:6px;">Retenu</span>' : ""}</td>
            <td class="mono" style="text-align:right;">${r.silhouette.toFixed(4)}</td>
            <td class="mono" style="text-align:right;">${r.davies_bouldin.toFixed(4)}</td>
            <td class="mono" style="text-align:right;">${r.calinski_harabasz.toFixed(1)}</td>
            <td class="mono" style="text-align:right; font-weight:700;">${r.stability_ari.toFixed(4)}</td>
            <td class="mono" style="text-align:right; font-weight:700; color:${i === 0 ? "var(--accent-emerald)" : "var(--text-primary)"};">${r.composite_score.toFixed(1)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}
