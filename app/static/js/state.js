/**
 * app/static/js/state.js
 * Store applicatif léger pour partager l'état entre les modules de vue.
 */

export const state = {
  overview: null,
  metrics: null,
  activeView: "command",
  theme: localStorage.getItem("tactiscope_theme") || "executive",
  selectedRoleId: 3,
  compareIdxA: null,
  compareIdxB: null,
  loadedViews: new Set(),
  lastScoutingResponse: null,
  lastSelectedRecRank: 1,
};

let toastTimer = null;
export function showToast(msg) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

export function fmtNum(n) {
  return Number(n).toLocaleString("fr-FR");
}
