/**
 * app/static/js/views/command.js
 * Vue 1 — Command Center 3D (KPI globaux, 3 Objectifs ML, Terrain 3D & Inspecteur de Rôle).
 */

import { state, fmtNum } from "../state.js";
import { initPitch3D, highlightPitchRole } from "../charts/pitch3d.js";

export function renderCommandView() {
  const ov = state.overview;
  const k = ov.kpis;

  // Sidebar live meta
  const setTxt = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  };
  setTxt("sb-players", fmtNum(k.n_players));
  setTxt("sb-teams", fmtNum(k.n_teams));
  setTxt("sb-seasons", `${k.n_seasons} saisons`);
  setTxt("sb-tm", `${k.tm_match_rate_pct} %`);

  // KPI strip
  const kpis = [
    { label: "Joueurs-Saisons (Top 5)", value: fmtNum(k.n_players), sub: `${k.n_seasons} saisons (2017–2026)` },
    { label: "Équipes-Saisons", value: fmtNum(k.n_teams), sub: `${k.n_team_styles} styles K-Means (ARI 0,912)` },
    { label: "Features & PCA", value: `${k.n_tactical_features} → ${k.pca_components}D`, sub: `${k.pca_variance_pct} % variance (Kaiser = Horn)` },
    { label: "Profils Hybrides GMM", value: fmtNum(k.n_hybrids), sub: `${k.hybrid_pct} % multi-rôles détectés` },
    { label: "Validation 5-fold CV", value: `${k.cv_accuracy_pct} %`, sub: `${k.cv_pure_accuracy_pct} % sur joueurs purs` },
    { label: "Écosystème Transfermarkt", value: `${k.tm_match_rate_pct} %`, sub: `${fmtNum(k.ecosystem_rows)} lignes sources` },
  ];

  const strip = document.getElementById("kpi-strip");
  strip.innerHTML = kpis
    .map(
      (item) => `
      <div class="kpi-tile">
        <div class="kpi-label">${item.label}</div>
        <div class="kpi-value">${item.value}</div>
        <div class="kpi-sub">${item.sub}</div>
      </div>`
    )
    .join("");

  // Role chips & inspector
  const grid = document.getElementById("pitch-role-grid");
  grid.innerHTML = ov.roles
    .map(
      (r) => `
      <button class="role-chip" data-role-id="${r.cluster_id}">
        <span class="role-dot" style="background:${r.color};"></span>
        <span>${r.short}</span>
      </button>`
    )
    .join("");

  grid.querySelectorAll(".role-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cid = Number(btn.dataset.roleId);
      selectRole(cid);
      highlightPitchRole(cid);
    });
  });

  initPitch3D("three-pitch-container", ov.roles, (cid) => selectRole(cid));
  selectRole(ov.roles[0]?.cluster_id ?? 3);
  highlightPitchRole(ov.roles[0]?.cluster_id ?? 3);
}

function selectRole(clusterId) {
  state.selectedRoleId = clusterId;
  const role = state.overview.roles.find((r) => r.cluster_id === clusterId);
  if (!role) return;

  document.querySelectorAll("#pitch-role-grid .role-chip").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.roleId) === clusterId);
  });

  const badge = document.getElementById("pitch-role-badge");
  badge.textContent = `Cluster C${role.cluster_id} • ${role.line || "Tactique"}`;

  const detail = document.getElementById("pitch-role-detail");
  const reps = (role.representative_players || []).slice(0, 4).join(" · ");
  detail.innerHTML = `
    <div style="padding:12px 14px; border-radius:10px; background:var(--bg-surface-2); border:1px solid var(--border-subtle); border-left:3px solid ${role.color};">
      <div style="font-family:var(--font-display); font-size:15px; font-weight:700; color:var(--text-primary); margin-bottom:4px;">
        ${role.name}
      </div>
      <p style="font-size:12.5px; color:var(--text-secondary); margin-bottom:8px;">
        ${role.description || "Profil tactique issu de la mixture gaussienne complète dans l'espace PCA 7D."}
      </p>
      <div style="display:flex; flex-wrap:wrap; gap:12px; font-size:12px; color:var(--text-secondary);">
        <span>Effectif train : <strong class="mono" style="color:var(--text-primary);">${fmtNum(role.count)}</strong> (${role.share_pct}%)</span>
        <span>Hybrides : <strong class="mono" style="color:var(--accent-amber);">${role.hybrid_pct ?? "—"}%</strong></span>
      </div>
      ${reps ? `<div style="margin-top:8px; font-size:11.5px; color:var(--text-muted);">Archétypes : <span style="color:var(--text-primary);">${reps}</span></div>` : ""}
    </div>
  `;
}
