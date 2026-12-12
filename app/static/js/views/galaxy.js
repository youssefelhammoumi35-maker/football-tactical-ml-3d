/**
 * app/static/js/views/galaxy.js
 * Objectif 1 — Galaxie PCA 3D Interactive & Inspecteur Dossier Joueur.
 */

import { apiGet } from "../api.js";
import { state, fmtNum } from "../state.js";
import { plotlyLayout, plotlyConfig, getPalette, onThemeChange } from "../theme.js";

let lastGalaxyPlayers = [];

export function initGalaxyView() {
  const ov = state.overview;
  fillSelect("gal-comp", [{ v: "ALL", t: "Tous championnats" }, ...ov.comps.map((c) => ({ v: c, t: c }))]);
  fillSelect("gal-season", [
    { v: "0", t: "Toutes saisons (9)" },
    ...ov.seasons.map((s) => ({ v: String(s.Season), t: s.Season_Label })),
  ]);
  fillSelect("gal-role", [
    { v: "-1", t: "Tous les rôles (9)" },
    ...ov.roles.map((r) => ({ v: String(r.cluster_id), t: r.short })),
  ]);

  document.getElementById("gal-season").value = String(ov.seasons[0]?.Season || 2526);

  document.getElementById("gal-apply-btn").addEventListener("click", loadGalaxy);
  document.getElementById("gal-color-mode").addEventListener("change", () => renderGalaxyPlot(lastGalaxyPlayers));
  document.getElementById("gal-search").addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadGalaxy();
  });

  onThemeChange(() => {
    if (lastGalaxyPlayers.length && state.activeView === "galaxy") renderGalaxyPlot(lastGalaxyPlayers);
  });

  loadGalaxy();
}

function fillSelect(id, opts) {
  const el = document.getElementById(id);
  if (!el) return;
  el.innerHTML = opts.map((o) => `<option value="${o.v}">${o.t}</option>`).join("");
}

export async function loadGalaxy() {
  const params = new URLSearchParams({
    comp: document.getElementById("gal-comp").value,
    season: document.getElementById("gal-season").value,
    role_id: document.getElementById("gal-role").value,
    only_hybrids: document.getElementById("gal-hybrids").checked ? "true" : "false",
    search: document.getElementById("gal-search").value.trim(),
    limit: "4000",
  });

  const badge = document.getElementById("galaxy-count-badge");
  badge.textContent = "Chargement…";

  const data = await apiGet(`/api/players?${params.toString()}`);
  lastGalaxyPlayers = data.players;
  badge.textContent = `${fmtNum(data.returned)} / ${fmtNum(data.total_matched)} joueurs`;
  renderGalaxyPlot(data.players);

  if (data.players.length > 0 && !document.getElementById("player-inspector").dataset.loaded) {
    inspectPlayer(data.players[0].idx);
  }
}

function renderGalaxyPlot(players) {
  const pal = getPalette();
  const mode = document.getElementById("gal-color-mode").value;
  let traces = [];

  if (mode === "entropy") {
    traces = [
      {
        type: "scatter3d",
        mode: "markers",
        x: players.map((p) => p.pc1),
        y: players.map((p) => p.pc2),
        z: players.map((p) => p.pc3),
        customdata: players.map((p) => p.idx),
        text: players.map(
          (p) =>
            `<b>${p.player}</b> (${p.squad} • ${p.season_label})<br>${p.role_short} (${p.prob_principal}%) | 2e: ${p.role_secondaire} (${p.prob_secondaire}%)<br>Entropie: ${p.entropy}${p.market_value_m ? ` • ${p.market_value_m} M€` : ""}`
        ),
        hoverinfo: "text",
        marker: {
          size: 4.5,
          color: players.map((p) => p.entropy),
          colorscale: "Viridis",
          opacity: 0.85,
          colorbar: { title: "Entropie", thickness: 12, tickfont: { color: pal.text } },
        },
      },
    ];
  } else {
    const byRole = new Map();
    players.forEach((p) => {
      if (!byRole.has(p.cluster_id)) byRole.set(p.cluster_id, []);
      byRole.get(p.cluster_id).push(p);
    });
    state.overview.roles.forEach((role) => {
      const grp = byRole.get(role.cluster_id) || [];
      if (!grp.length) return;
      traces.push({
        type: "scatter3d",
        mode: "markers",
        name: role.short,
        x: grp.map((p) => p.pc1),
        y: grp.map((p) => p.pc2),
        z: grp.map((p) => p.pc3),
        customdata: grp.map((p) => p.idx),
        text: grp.map(
          (p) =>
            `<b>${p.player}</b> (${p.squad} • ${p.season_label})<br>${p.role_short} (${p.prob_principal}%)${p.is_hybrid ? ` • Hybride (${p.role_secondaire} ${p.prob_secondaire}%)` : ""}${p.market_value_m ? `<br>Valeur : ${p.market_value_m} M€` : ""}`
        ),
        hoverinfo: "text",
        marker: { size: 4.2, color: role.color, opacity: 0.84 },
      });
    });
  }

  const plotEl = document.getElementById("galaxy-plot");
  Plotly.react(
    plotEl,
    traces,
    plotlyLayout({
      margin: { t: 10, b: 10, l: 10, r: 10 },
      legend: { orientation: "h", y: -0.02, font: { size: 10.5, color: pal.text } },
      scene: {
        bgcolor: "rgba(0,0,0,0)",
        xaxis: { title: "PC1 (Offensif)", gridcolor: pal.grid, zerolinecolor: pal.zero, color: pal.muted },
        yaxis: { title: "PC2 (Construction)", gridcolor: pal.grid, zerolinecolor: pal.zero, color: pal.muted },
        zaxis: { title: "PC3 (Direct/Aérien)", gridcolor: pal.grid, zerolinecolor: pal.zero, color: pal.muted },
      },
    }),
    plotlyConfig()
  );

  plotEl.removeAllListeners?.("plotly_click");
  plotEl.on("plotly_click", (ev) => {
    const idx = ev.points?.[0]?.customdata;
    if (idx !== undefined) inspectPlayer(idx);
  });
}

export async function inspectPlayer(playerIdx) {
  const box = document.getElementById("player-inspector");
  const badge = document.getElementById("insp-badge");
  box.dataset.loaded = "1";

  const d = await apiGet(`/api/players/${playerIdx}`, { useCache: true });
  badge.className = d.is_hybrid ? "badge badge-amber" : "badge badge-emerald";
  badge.textContent = d.is_hybrid ? `Hybride • H=${d.entropy}` : `Pur • ${d.prob_principal}%`;

  const mvTxt = d.market_value_m !== null ? `${d.market_value_m} M€` : "N/A";
  const footTxt = d.foot && d.foot !== "unknown" ? d.foot : "—";
  const heightTxt = d.height_cm ? `${d.height_cm} cm` : "—";

  box.innerHTML = `
    <div style="padding:12px 14px; border-radius:10px; background:var(--bg-surface-2); border:1px solid var(--border-subtle); border-left:3px solid ${d.role_color}; margin-bottom:12px;">
      <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:8px;">
        <div>
          <div style="font-family:var(--font-display); font-size:17px; font-weight:800;">${d.player}</div>
          <div style="font-size:12px; color:var(--text-secondary);">${d.squad} • ${d.comp} • ${d.season_label}</div>
        </div>
        <div class="mono" style="font-size:15px; font-weight:700; color:var(--accent-emerald);">${mvTxt}</div>
      </div>
      <div style="display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; font-size:11.5px; color:var(--text-secondary);">
        <span class="badge badge-neutral">${d.age ?? "—"} ans</span>
        <span class="badge badge-neutral">${d.min} min</span>
        <span class="badge badge-neutral">${d.gls}B / ${d.ast}P</span>
        <span class="badge badge-neutral">Pied : ${footTxt}</span>
        <span class="badge badge-neutral">${heightTxt}</span>
      </div>
    </div>

    <div style="font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:var(--text-muted); margin-bottom:6px;">
      Probabilités GMM (Top 5 rôles)
    </div>
    <div class="prob-stack" style="margin-bottom:14px;">
      ${d.probabilities
        .slice(0, 5)
        .map(
          (p) => `
        <div class="prob-row">
          <span class="prob-label">${p.role_short}</span>
          <div class="prob-track"><div class="prob-fill" style="width:${p.prob_pct}%; background:${p.color};"></div></div>
          <span class="prob-pct">${p.prob_pct}%</span>
        </div>`
        )
        .join("")}
    </div>

    <div style="font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:var(--text-muted); margin-bottom:6px;">
      Sosies Statistiques (PCA 7D)
    </div>
    <div style="display:flex; flex-direction:column; gap:5px; margin-bottom:12px;">
      ${d.similar_players
        .map(
          (s) => `
        <button class="role-chip sim-jump-btn" data-idx="${s.player_idx}" style="justify-content:space-between; width:100%;">
          <span>${s.player} <span style="font-weight:400; color:var(--text-muted);">(${s.squad} ${s.season_label})</span></span>
          <span class="mono" style="color:var(--accent-emerald);">${s.similarity_pct}%</span>
        </button>`
        )
        .join("")}
    </div>
  `;

  box.querySelectorAll(".sim-jump-btn").forEach((btn) => {
    btn.addEventListener("click", () => inspectPlayer(Number(btn.dataset.idx)));
  });
}
