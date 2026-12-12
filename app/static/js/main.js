/**
 * app/static/js/main.js
 * Bootstrapper ES Modules : initialisation, routeur hash, palette Ctrl+K et thèmes.
 */

import { apiGet } from "./api.js";
import { state, showToast } from "./state.js";
import { applyTheme } from "./theme.js";
import { renderCommandView } from "./views/command.js";
import { initSimulatorView } from "./views/simulator.js";
import { initGalaxyView, inspectPlayer } from "./views/galaxy.js";
import { initCompareView } from "./views/compare.js";
import { initTeamsView } from "./views/teams.js";
import { initScoutingView, launchScoutingForClub } from "./views/scouting.js";
import { initBenchmarksView } from "./views/benchmarks.js";

const VIEW_TITLES = {
  command: "Command Center 3D",
  simulator: "Objectif 1 • Simulateur Multi-ML",
  galaxy: "Objectif 1 • Galaxie PCA 3D",
  compare: "Objectif 1 • Comparateur Radar",
  teams: "Objectif 2 • Cube Tactique 3D Équipes",
  scouting: "Objectif 3 • Scouting & Moneyball",
  benchmarks: "Validation • Benchmarks (3 Axes)",
};

const VIEW_INIT = {
  simulator: initSimulatorView,
  galaxy: initGalaxyView,
  compare: initCompareView,
  teams: initTeamsView,
  scouting: initScoutingView,
  benchmarks: initBenchmarksView,
};

export async function switchView(viewName) {
  if (!VIEW_TITLES[viewName]) viewName = "command";
  state.activeView = viewName;
  window.history.replaceState(null, "", `#${viewName}`);

  document.querySelectorAll(".view-section").forEach((s) => s.classList.toggle("active", s.id === `view-${viewName}`));
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));

  const titleEl = document.getElementById("topbar-view-title");
  if (titleEl) titleEl.textContent = VIEW_TITLES[viewName];

  if (!state.loadedViews.has(viewName) && VIEW_INIT[viewName]) {
    state.loadedViews.add(viewName);
    await VIEW_INIT[viewName]();
  }

  // Trigger clean Plotly resize on newly visible view
  setTimeout(() => window.dispatchEvent(new Event("resize")), 60);
}

function setupCommandPalette() {
  const backdrop = document.getElementById("cmd-modal-backdrop");
  const input = document.getElementById("cmd-input");
  const results = document.getElementById("cmd-results");
  let timer = null;

  const openModal = () => {
    backdrop.classList.add("open");
    input.value = "";
    input.focus();
  };
  const closeModal = () => backdrop.classList.remove("open");

  document.getElementById("cmd-open-btn").addEventListener("click", openModal);
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) closeModal();
  });

  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openModal();
    } else if (e.key === "Escape" && backdrop.classList.contains("open")) {
      closeModal();
    }
  });

  input.addEventListener("input", () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (q.length < 2) {
      results.innerHTML = `<div style="padding:18px; text-align:center; color:var(--text-muted); font-size:12.5px;">Tape au moins 2 caractères pour explorer 13 114 joueurs et 876 équipes.</div>`;
      return;
    }
    timer = setTimeout(async () => {
      try {
        const data = await apiGet(`/api/search/global?q=${encodeURIComponent(q)}`);
        let html = "";
        if (data.players.length) {
          html += `<div class="cmd-section-title">Joueurs (Ouvrir dans Galaxie 3D)</div>`;
          html += data.players
            .map(
              (p) => `
              <div class="cmd-item" data-type="player" data-idx="${p.idx}">
                <div>
                  <div class="cmd-item-title">${p.player}</div>
                  <div class="cmd-item-sub">${p.squad} • ${p.season_label} • ${p.role_short}</div>
                </div>
                <span class="badge badge-neutral mono">${p.market_value_m !== null ? `${p.market_value_m} M€` : p.season_label}</span>
              </div>`
            )
            .join("");
        }
        if (data.teams.length) {
          html += `<div class="cmd-section-title">Clubs (Ouvrir dans Scouting Tactical Fit)</div>`;
          html += data.teams
            .map(
              (t) => `
              <div class="cmd-item" data-type="team" data-squad="${t.squad}" data-season="${t.season}">
                <div>
                  <div class="cmd-item-title">${t.squad}</div>
                  <div class="cmd-item-sub">${t.comp} • ${t.season_label}</div>
                </div>
                <span class="badge badge-emerald">${t.style_short}</span>
              </div>`
            )
            .join("");
        }
        if (!html) {
          html = `<div style="padding:18px; text-align:center; color:var(--text-muted); font-size:12.5px;">Aucun résultat pour « ${q} ».</div>`;
        }
        results.innerHTML = html;

        results.querySelectorAll(".cmd-item").forEach((item) => {
          item.addEventListener("click", async () => {
            closeModal();
            if (item.dataset.type === "player") {
              await switchView("galaxy");
              await inspectPlayer(Number(item.dataset.idx));
            } else if (item.dataset.type === "team") {
              await switchView("scouting");
              await launchScoutingForClub(item.dataset.squad, Number(item.dataset.season));
            }
          });
        });
      } catch (err) {
        console.error(err);
      }
    }, 170);
  });
}

async function bootstrap() {
  applyTheme(state.theme);

  // Navigation buttons
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  // Objective cards quick-jump
  document.querySelectorAll("[data-jump]").forEach((card) => {
    card.addEventListener("click", () => switchView(card.dataset.jump));
  });

  // Theme switcher
  document.querySelectorAll(".theme-seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyTheme(btn.dataset.themeId);
      showToast(`Thème activé : ${btn.textContent}`);
    });
  });

  // Sidebar collapse
  const shell = document.getElementById("app-shell");
  document.getElementById("sidebar-toggle").addEventListener("click", () => {
    shell.classList.toggle("sidebar-collapsed");
    setTimeout(() => window.dispatchEvent(new Event("resize")), 210);
  });

  setupCommandPalette();

  try {
    const [overview, metrics] = await Promise.all([
      apiGet("/api/overview", { useCache: true }),
      apiGet("/api/metrics", { useCache: true }),
    ]);
    state.overview = overview;
    state.metrics = metrics;

    renderCommandView();
    state.loadedViews.add("command");

    const hashView = window.location.hash.replace("#", "").trim();
    if (hashView && hashView !== "command" && VIEW_TITLES[hashView]) {
      await switchView(hashView);
    }
  } catch (err) {
    showToast("Erreur de chargement API — vérifie le serveur FastAPI.");
    console.error(err);
  }
}

document.addEventListener("DOMContentLoaded", bootstrap);
