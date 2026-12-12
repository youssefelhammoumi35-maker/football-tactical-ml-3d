/**
 * app/static/js/views/benchmarks.js
 * Synthèse scientifique complète — Benchmarks comparatifs sur les 3 objectifs ML.
 */

import { state } from "../state.js";
import { plotlyLayout, plotlyConfig, getPalette, onThemeChange } from "../theme.js";

export function initBenchmarksView() {
  renderAllBenchmarks();
  onThemeChange(() => {
    if (state.activeView === "benchmarks") renderAllBenchmarks();
  });
}

export function renderAllBenchmarks() {
  const m = state.metrics;
  if (!m) return;
  const pal = getPalette();

  // 1. PCA Scree & Cumulative Variance
  const pca = m.pca;
  const pcs = (pca.explained_variance_ratio || []).slice(0, 12);
  const cum = (pca.cumulative_variance_ratio || []).slice(0, 12);
  Plotly.react(
    "bench-pca-plot",
    [
      { type: "bar", name: "Variance indiv. (%)", x: pcs.map((_, i) => `PC${i + 1}`), y: pcs.map((v) => +(v * 100).toFixed(2)), marker: { color: pal.accent } },
      { type: "scatter", mode: "lines+markers", name: "Cumulée (%)", yaxis: "y2", x: cum.map((_, i) => `PC${i + 1}`), y: cum.map((v) => +(v * 100).toFixed(2)), line: { color: pal.accent2, width: 2.5 } },
    ],
    plotlyLayout({
      title: { text: "PCA — Variance Expliquée (Kaiser = Horn = 7 axes)", font: { size: 13 } },
      yaxis: { title: "Variance (%)", gridcolor: pal.grid },
      yaxis2: { title: "Cumulée (%)", overlaying: "y", side: "right", range: [0, 100], showgrid: false },
      legend: { orientation: "h", y: -0.2 },
    }),
    plotlyConfig()
  );

  // 2. GMM BIC Grid
  const gmmGrid = m.clustering.gmm_grid || [];
  const covTypes = ["full", "diag", "tied"];
  const covColors = { full: pal.accent2, diag: pal.accent, tied: pal.accent3 };
  Plotly.react(
    "bench-bic-plot",
    covTypes.map((ct) => {
      const sub = gmmGrid.filter((r) => r.covariance_type === ct).sort((a, b) => a.k - b.k);
      return {
        type: "scatter",
        mode: "lines+markers",
        name: `GMM (${ct})`,
        x: sub.map((r) => r.k),
        y: sub.map((r) => r.bic),
        line: { color: covColors[ct], width: ct === "full" ? 3 : 2 },
      };
    }),
    plotlyLayout({
      title: { text: "Grille BIC GMM (plus bas = meilleur)", font: { size: 13 } },
      xaxis: { title: "Nombre de rôles (K)", dtick: 1, gridcolor: pal.grid },
      yaxis: { title: "BIC", gridcolor: pal.grid },
      legend: { orientation: "h", y: -0.2 },
    }),
    plotlyConfig()
  );

  // 3. Supervised 5-fold CV Benchmark
  const cv = m.validation.cv_benchmark || [];
  Plotly.react(
    "bench-cv-plot",
    [
      { type: "bar", name: "Accuracy Globale (%)", x: cv.map((r) => r.model), y: cv.map((r) => +(r.accuracy_mean * 100).toFixed(2)), marker: { color: pal.accent } },
      { type: "bar", name: "Joueurs Purs (%)", x: cv.map((r) => r.model), y: cv.map((r) => +(r.accuracy_pure_players * 100).toFixed(2)), marker: { color: pal.accent2 } },
    ],
    plotlyLayout({
      barmode: "group",
      title: { text: "Validation Supervisée 5-fold CV (4 Classifieurs)", font: { size: 13 } },
      yaxis: { title: "Accuracy (%)", range: [80, 100], gridcolor: pal.grid },
      legend: { orientation: "h", y: -0.22 },
    }),
    plotlyConfig()
  );

  // 4. Confusion Matrix
  const cm = m.validation.confusion_matrix_normalized || [];
  const cmLabels = (m.validation.class_labels_short || []).length ? m.validation.class_labels_short : cm.map((_, i) => `C${i}`);
  Plotly.react(
    "bench-cm-plot",
    [
      {
        type: "heatmap",
        z: cm.map((row) => row.map((v) => +(v * 100).toFixed(1))),
        x: cmLabels,
        y: cmLabels,
        colorscale: "Blues",
        hovertemplate: "Réel: %{y}<br>Prédit: %{x}<br>%{z}%<extra></extra>",
      },
    ],
    plotlyLayout({
      title: { text: "Matrice de Confusion Normalisée (HistGradientBoosting)", font: { size: 13 } },
      margin: { t: 36, b: 70, l: 96, r: 20 },
      xaxis: { tickangle: -30 },
    }),
    plotlyConfig()
  );

  // 5. Top Feature Importances
  const fi = (m.validation.feature_importance || []).slice(0, 12).reverse();
  Plotly.react(
    "bench-imp-plot",
    [
      {
        type: "bar",
        orientation: "h",
        x: fi.map((f) => f.importance_mean ?? f.importance),
        y: fi.map((f) => m.feature_labels_fr?.[f.feature] || f.feature),
        marker: { color: pal.accent },
      },
    ],
    plotlyLayout({
      title: { text: "Top 12 Variables Discriminantes (Permutation Importance)", font: { size: 13 } },
      margin: { t: 36, b: 40, l: 190, r: 24 },
      xaxis: { title: "Importance moyenne", gridcolor: pal.grid },
    }),
    plotlyConfig()
  );

  // 6. Objectif 2 — Team Clustering Benchmark
  const tb = m.team_styles.algorithm_benchmark || [];
  Plotly.react(
    "bench-team-algo-plot",
    [
      {
        type: "bar",
        x: tb.map((r) => r.algorithm),
        y: tb.map((r) => r.composite_score),
        text: tb.map((r) => `${r.composite_score}`),
        textposition: "outside",
        marker: { color: tb.map((_, i) => (i === 0 ? pal.accent2 : pal.accent)) },
      },
    ],
    plotlyLayout({
      title: { text: "Objectif 2 — Score Composite des 5 Algorithmes (/100)", font: { size: 13 } },
      yaxis: { range: [0, 112], gridcolor: pal.grid },
    }),
    plotlyConfig()
  );

  // 7. Micro-Macro Lift Heatmap
  const liftObj = m.team_styles.role_lift_by_style || {};
  const styleKeys = Object.keys(liftObj);
  if (styleKeys.length) {
    const roleKeys = Object.keys(liftObj[styleKeys[0]] || {});
    Plotly.react(
      "bench-lift-plot",
      [
        {
          type: "heatmap",
          z: styleKeys.map((sk) => roleKeys.map((rk) => +(liftObj[sk][rk] || 1).toFixed(2))),
          x: roleKeys,
          y: styleKeys,
          colorscale: "RdBu",
          reversescale: true,
          zmid: 1.0,
        },
      ],
      plotlyLayout({
        title: { text: "Matrice Micro-Macro (Lift Rôles GMM × Styles Équipes)", font: { size: 13 } },
        margin: { t: 36, b: 74, l: 140, r: 20 },
        xaxis: { tickangle: -28 },
      }),
      plotlyConfig()
    );
  }

  // 8 & 9. Objectif 3 — Tactical Fit Benchmark
  const fb = m.tactical_fit?.benchmark || [];
  if (fb.length) {
    Plotly.react(
      "bench-fit-auc-plot",
      [
        {
          type: "bar",
          orientation: "h",
          x: fb.map((r) => r.roc_auc).reverse(),
          y: fb.map((r) => r.short_name || r.algorithm).reverse(),
          marker: { color: fb.map((_, i) => (i === 0 ? pal.accent2 : pal.accent)).reverse() },
        },
      ],
      plotlyLayout({
        title: { text: "Objectif 3 — ROC-AUC (5-fold GroupKFold par club)", font: { size: 13 } },
        margin: { t: 36, b: 40, l: 145, r: 20 },
        xaxis: { range: [0.5, 0.88], gridcolor: pal.grid },
      }),
      plotlyConfig()
    );

    Plotly.react(
      "bench-fit-p10-plot",
      [
        {
          type: "bar",
          orientation: "h",
          x: fb.map((r) => r.precision_at_10).reverse(),
          y: fb.map((r) => r.short_name || r.algorithm).reverse(),
          marker: { color: fb.map((_, i) => (i === 0 ? pal.accent3 : pal.accent)).reverse() },
        },
      ],
      plotlyLayout({
        title: { text: "Objectif 3 — Precision@10 (%) en Recrutement", font: { size: 13 } },
        margin: { t: 36, b: 40, l: 145, r: 20 },
        xaxis: { range: [0, 80], gridcolor: pal.grid },
      }),
      plotlyConfig()
    );
  }

  // 10. Audit Optimisations ML v2.1
  const opt = m.optimizations;
  const optBox = document.getElementById("bench-optimizations-body");
  if (opt && optBox) {
    const cal = opt.calibration_and_parity;
    const eb = opt.empirical_bayes_shrinkage;
    const padj = opt.padj_defensive_stats;
    const bt = opt.tactical_fit_optimization?.temporal_transfer_backtest;

    optBox.innerHTML = `
      <div class="grid-2" style="margin-bottom:0;">
        <div class="kpi-tile">
          <div class="kpi-label">1. Temperature Scaling (HistGB 5-fold, T=${cal.optimal_temperature})</div>
          <div class="kpi-value" style="color:var(--accent-emerald);">Log-Loss ${cal.hgb_raw.log_loss} → ${cal.hgb_calibrated.log_loss}</div>
          <div class="kpi-sub">Réduction de <strong>${cal.log_loss_reduction_pct}%</strong> du Log-Loss • Accuracy préservée (${cal.hgb_calibrated.accuracy_pct}%) • Brier ${cal.hgb_raw.brier_score} → ${cal.hgb_calibrated.brier_score}.</div>
        </div>
        <div class="kpi-tile">
          <div class="kpi-label">2. Empirical Bayes Shrinkage (Drift 2025-26)</div>
          <div class="kpi-value" style="color:var(--accent-primary);">${eb.raw_2526_hybrid_rate_pct}% → ${eb.stabilized_2526_hybrid_rate_pct}%</div>
          <div class="kpi-sub">Lissage bayésien (m₀ = ${eb.recommended_m0_minutes} min) rapprochant 2025-26 du taux historique (${eb.historical_hybrid_rate_pct}%).</div>
        </div>
        <div class="kpi-tile">
          <div class="kpi-label">3. Possession-Adjusted Defense (PAdj StatsBomb)</div>
          <div class="kpi-value" style="color:var(--accent-amber);">|r| ${padj.mean_abs_corr_raw} → ${padj.mean_abs_corr_padj}</div>
          <div class="kpi-sub">Réduction du biais de possession sur 7 métriques défensives (tacles, interceptions, blocs, dégagements).</div>
        </div>
        <div class="kpi-tile">
          <div class="kpi-label">4. Backtest Temporel (${bt.n_real_transfers_evaluated} Vrais Transferts 2024-25)</div>
          <div class="kpi-value" style="color:var(--accent-emerald);">${bt.mean_fit_actual_new_club_pct}% (Lift ${bt.lift_vs_random_x}×)</div>
          <div class="kpi-sub">Entraîné strictement ≤ 2023-24 • Titulaires ≥1800m : <strong>${bt.mean_fit_high_minutes_1800plus_pct}%</strong> vs &lt;1800m : ${bt.mean_fit_lower_minutes_pct}% (hasard : 20%).</div>
        </div>
      </div>
    `;
  }
}
