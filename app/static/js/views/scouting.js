/**
 * app/static/js/views/scouting.js
 * Objectif 3 — Moteur de Recrutement Tactical Fit & Mode Moneyball Transfermarkt.
 */

import { apiGet } from "../api.js";
import { state, showToast } from "../state.js";
import { plotlyLayout, plotlyConfig, getPalette, onThemeChange } from "../theme.js";

export async function initScoutingView() {
  const ov = state.overview;
  fillSelect("fit-squad", ov.squads.map((q) => ({ v: q, t: q })));
  fillSelect("fit-season", ov.seasons.map((s) => ({ v: String(s.Season), t: s.Season_Label })));
  fillSelect("fit-role", [
    { v: "-1", t: "Tous les rôles" },
    ...ov.roles.map((r) => ({ v: String(r.cluster_id), t: r.name })),
  ]);
  fillSelect("fit-comp", [{ v: "ALL", t: "Tout le Top 5" }, ...ov.comps.map((c) => ({ v: c, t: c }))]);

  setOptionIfExists("fit-squad", "Arsenal");
  document.getElementById("fit-season").value = String(ov.seasons[0]?.Season || 2526);
  document.getElementById("fit-role").value = "5";

  document.getElementById("fit-run-btn").addEventListener("click", runScouting);
  ["fit-algo", "fit-sort-mode"].forEach((id) => {
    document.getElementById(id).addEventListener("change", runScouting);
  });

  onThemeChange(() => {
    if (state.lastScoutingResponse && state.activeView === "scouting") {
      renderMoneyballPlot(state.lastScoutingResponse);
      const rec = state.lastScoutingResponse.recommendations.find((r) => r.rank === state.lastSelectedRecRank)
        || state.lastScoutingResponse.recommendations[0];
      if (rec) renderSelectedRecRadar(state.lastScoutingResponse, rec);
    }
  });

  renderAlgoTable();
  await runScouting();
}

function fillSelect(id, opts) {
  const el = document.getElementById(id);
  if (el) el.innerHTML = opts.map((o) => `<option value="${o.v}">${o.t}</option>`).join("");
}

function setOptionIfExists(id, value) {
  const el = document.getElementById(id);
  if (!el) return;
  if (Array.from(el.options).some((o) => o.value === value)) el.value = value;
}

export async function launchScoutingForClub(squad, season) {
  setOptionIfExists("fit-squad", squad);
  if (season) setOptionIfExists("fit-season", String(season));
  await runScouting();
}

export async function runScouting() {
  const squad = document.getElementById("fit-squad").value;
  const season = document.getElementById("fit-season").value;
  const roleId = document.getElementById("fit-role").value;
  const maxAge = document.getElementById("fit-max-age").value;
  const maxBudget = document.getElementById("fit-max-budget").value;
  const foot = document.getElementById("fit-foot").value;
  const comp = document.getElementById("fit-comp").value;
  const minMin = document.getElementById("fit-min-min").value;
  const algo = document.getElementById("fit-algo").value;
  const sortMode = document.getElementById("fit-sort-mode").value;

  const params = new URLSearchParams({
    squad,
    season,
    role_id: roleId,
    comp_filter: comp,
    foot_filter: foot,
    min_minutes: minMin || "900",
    algorithm: algo,
    sort_mode: sortMode,
    top_n: "12",
  });
  if (maxAge) params.set("max_age", maxAge);
  if (maxBudget) params.set("max_budget_m", maxBudget);

  try {
    const res = await apiGet(`/api/recommend/players-for-team?${params.toString()}`);
    state.lastScoutingResponse = res;
    renderScoutingResults(res);
  } catch (err) {
    showToast(`Club indisponible sur cette saison (${err.message.slice(0, 60)})`);
  }
}

function renderScoutingResults(res) {
  const t = res.team;
  document.getElementById("fit-team-banner").innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:14px;">
      <div>
        <div style="font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:var(--accent-primary);">
          Profil Tactique du Club Cible • ${t.comp}
        </div>
        <div style="font-family:var(--font-display); font-size:19px; font-weight:800; margin-top:2px;">
          ${t.squad} <span style="color:var(--text-muted); font-weight:600;">(${t.season_label})</span>
        </div>
        <div style="font-size:13px; color:var(--text-secondary); margin-top:2px;">
          Style détecté (K-Means) : <strong style="color:var(--text-primary);">${t.style_name}</strong>
        </div>
      </div>
      <div style="display:flex; gap:10px; flex-wrap:wrap;">
        <div class="kpi-tile" style="padding:8px 14px;"><span class="kpi-label">Possession</span><span class="mono" style="font-size:15px; font-weight:700;">${t.possession_100}/100</span></div>
        <div class="kpi-tile" style="padding:8px 14px;"><span class="kpi-label">Pressing Haut</span><span class="mono" style="font-size:15px; font-weight:700;">${t.pressing_haut_100}/100</span></div>
        <div class="kpi-tile" style="padding:8px 14px;"><span class="kpi-label">Verticalité</span><span class="mono" style="font-size:15px; font-weight:700;">${t.verticalite_100}/100</span></div>
      </div>
    </div>
  `;

  document.getElementById("fit-cand-count").textContent = `${res.candidates_evaluated} candidats évalués`;

  const list = document.getElementById("fit-rec-list");
  if (!res.recommendations.length) {
    list.innerHTML = `<p style="color:var(--text-secondary); font-size:13px;">Aucun joueur ne satisfait ces filtres stricts. Assouplis le budget ou les minutes minimales.</p>`;
    Plotly.purge("fit-radar-plot");
    Plotly.purge("fit-moneyball-plot");
    return;
  }

  const isMB = res.sort_mode === "moneyball";
  list.innerHTML = res.recommendations
    .map(
      (r, idx) => `
      <div class="rec-row ${idx === 0 ? "active" : ""}" data-rank="${r.rank}">
        <div class="rec-rank">#${r.rank}</div>
        <div>
          <div class="rec-name">${r.player}</div>
          <div class="rec-meta">${r.squad} (${r.season_label}) • ${r.age ?? "—"} ans • ${r.role_short}${r.foot && r.foot !== "unknown" ? ` • ${r.foot}` : ""}</div>
        </div>
        <div class="rec-score-box">
          <div class="rec-score">${isMB ? r.moneyball_score : r.tactical_fit_score}%</div>
          <div class="rec-mv">${r.market_value_m !== null ? `${r.market_value_m} M€` : "Prix N/A"}</div>
        </div>
      </div>`
    )
    .join("");

  list.querySelectorAll(".rec-row").forEach((row) => {
    row.addEventListener("click", () => {
      const rank = Number(row.dataset.rank);
      state.lastSelectedRecRank = rank;
      list.querySelectorAll(".rec-row").forEach((r) => r.classList.toggle("active", Number(r.dataset.rank) === rank));
      const rec = res.recommendations.find((x) => x.rank === rank);
      if (rec) renderSelectedRecRadar(res, rec);
    });
  });

  state.lastSelectedRecRank = 1;
  renderSelectedRecRadar(res, res.recommendations[0]);
  renderMoneyballPlot(res);
}

function renderSelectedRecRadar(res, rec) {
  const pal = getPalette();
  const labels = [...rec.radar.labels, rec.radar.labels[0]];
  const protoVals = res.prototype_radar_z || [];
  const traces = [
    {
      type: "scatterpolar",
      name: `${rec.player} (${rec.squad})`,
      r: [...rec.radar.z_values, rec.radar.z_values[0]],
      theta: labels,
      fill: "toself",
      fillcolor: "rgba(16,185,129,0.20)",
      line: { color: "#10b981", width: 2.4 },
    },
  ];
  if (protoVals.length === rec.radar.labels.length) {
    traces.push({
      type: "scatterpolar",
      name: `Prototype ${res.team.squad}`,
      r: [...protoVals, protoVals[0]],
      theta: labels,
      fill: "toself",
      fillcolor: "rgba(59,130,246,0.14)",
      line: { color: "#3b82f6", width: 2.0, dash: "dot" },
    });
  }

  Plotly.react(
    "fit-radar-plot",
    traces,
    plotlyLayout({
      margin: { t: 28, b: 36, l: 44, r: 44 },
      legend: { orientation: "h", y: -0.15, font: { color: pal.text } },
      polar: {
        bgcolor: "rgba(0,0,0,0)",
        radialaxis: { visible: true, range: [-2.0, 3.0], gridcolor: pal.grid },
        angularaxis: { gridcolor: pal.grid, tickfont: { size: 10, color: pal.text } },
      },
    }),
    plotlyConfig()
  );

  const shap = rec.shap_explanation || { top_positive: [], top_negative: [] };
  const renderShapRow = (item, isPos) => `
    <div style="display:grid; grid-template-columns:1fr 70px; gap:8px; align-items:center; padding:4px 8px; border-radius:6px; background:var(--bg-surface-2); font-size:11.5px;">
      <span style="color:var(--text-primary);">${item.label}</span>
      <span class="mono" style="text-align:right; font-weight:700; color:${isPos ? "var(--accent-emerald)" : "var(--accent-rose)"};">
        ${isPos ? "+" : ""}${item.shap_value} (${isPos ? "+" : ""}${item.impact_pct}%)
      </span>
    </div>`;

  document.getElementById("fit-selected-explain").innerHTML = `
    <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-bottom:12px;">
      <div class="kpi-tile" style="padding:8px 10px;"><span class="kpi-label">Fit Global</span><span class="mono" style="font-size:15px; font-weight:700; color:var(--accent-emerald);">${rec.tactical_fit_score}%</span></div>
      <div class="kpi-tile" style="padding:8px 10px;"><span class="kpi-label">Style LogReg</span><span class="mono" style="font-size:15px; font-weight:700;">${rec.logreg_style_score}%</span></div>
      <div class="kpi-tile" style="padding:8px 10px;"><span class="kpi-label">Rôle GMM</span><span class="mono" style="font-size:15px; font-weight:700;">${rec.role_fit_score}%</span></div>
      <div class="kpi-tile" style="padding:8px 10px;"><span class="kpi-label">Indice ROI</span><span class="mono" style="font-size:15px; font-weight:700; color:var(--accent-amber);">${rec.moneyball_score}</span></div>
    </div>
    ${
      shap.top_positive.length || shap.top_negative.length
        ? `
      <div style="border-top:1px solid var(--border-subtle); padding-top:10px;">
        <div style="font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:var(--text-muted); margin-bottom:6px;">
          Explicabilité Individuelle SHAP (Contributions Log-Odds au Style du Club)
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px;">
          <div style="display:flex; flex-direction:column; gap:4px;">
            <div style="font-size:10.5px; font-weight:600; color:var(--accent-emerald);">Facteurs d'Adéquation (+)</div>
            ${shap.top_positive.map((it) => renderShapRow(it, true)).join("") || '<span style="font-size:11px; color:var(--text-muted);">—</span>'}
          </div>
          <div style="display:flex; flex-direction:column; gap:4px;">
            <div style="font-size:10.5px; font-weight:600; color:var(--accent-rose);">Points de Vigilance (−)</div>
            ${shap.top_negative.map((it) => renderShapRow(it, false)).join("") || '<span style="font-size:11px; color:var(--text-muted);">Aucun écart négatif majeur</span>'}
          </div>
        </div>
      </div>`
        : ""
    }
  `;
}

function renderMoneyballPlot(res) {
  const pal = getPalette();
  const pts = res.moneyball_scatter || [];
  if (!pts.length) {
    Plotly.purge("fit-moneyball-plot");
    return;
  }

  Plotly.react(
    "fit-moneyball-plot",
    [
      {
        type: "scatter",
        mode: "markers+text",
        x: pts.map((p) => p.mv),
        y: pts.map((p) => p.fit),
        text: pts.slice(0, 10).map((p) => p.player).concat(Array(Math.max(0, pts.length - 10)).fill("")),
        textposition: "top center",
        textfont: { size: 10, color: pal.text },
        hovertext: pts.map(
          (p) => `<b>${p.player}</b> (${p.squad}, ${p.age ?? "—"} ans)<br>Fit Tactique: ${p.fit}% | Valeur: ${p.mv} M€<br>Score Moneyball: ${p.moneyball}`
        ),
        hoverinfo: "text",
        marker: {
          size: pts.map((p) => Math.max(8, Math.min(20, p.moneyball / 4.2))),
          color: pts.map((p) => p.moneyball),
          colorscale: "Viridis",
          showscale: true,
          colorbar: { title: "ROI", thickness: 12, tickfont: { color: pal.text } },
          line: { width: 1, color: "rgba(255,255,255,0.4)" },
        },
      },
    ],
    plotlyLayout({
      margin: { t: 24, b: 48, l: 54, r: 24 },
      xaxis: { title: "Valeur Marchande Transfermarkt (M€)", gridcolor: pal.grid },
      yaxis: { title: "Tactical Fit Score (%)", gridcolor: pal.grid },
    }),
    plotlyConfig()
  );
}

function renderAlgoTable() {
  const bench = state.metrics?.tactical_fit?.benchmark || [];
  const wrap = document.getElementById("fit-algo-inline-table");
  if (!wrap || !bench.length) return;

  wrap.innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Algorithme ML (5-fold GroupKFold)</th>
          <th>Famille</th>
          <th style="text-align:right;">ROC-AUC (↑)</th>
          <th style="text-align:right;">Precision@10</th>
          <th style="text-align:right;">NDCG@10</th>
          <th style="text-align:right;">Gap σ (↑)</th>
          <th style="text-align:right;">Temps</th>
        </tr>
      </thead>
      <tbody>
        ${bench
          .map(
            (r, i) => `
          <tr class="${i === 0 ? "row-highlight" : ""}">
            <td><strong>${r.algorithm}</strong> ${i === 0 ? '<span class="badge badge-emerald" style="margin-left:6px;">Retenu</span>' : ""}</td>
            <td style="color:var(--text-secondary);">${r.family}</td>
            <td class="mono" style="text-align:right; font-weight:700; color:${i === 0 ? "var(--accent-emerald)" : "var(--text-primary)"};">${r.roc_auc.toFixed(4)}</td>
            <td class="mono" style="text-align:right;">${r.precision_at_10.toFixed(2)} %</td>
            <td class="mono" style="text-align:right;">${r.ndcg_at_10.toFixed(4)}</td>
            <td class="mono" style="text-align:right;">+${r.separation_gap_sigma.toFixed(3)}σ</td>
            <td class="mono" style="text-align:right;">${r.time_sec.toFixed(2)} s</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}
