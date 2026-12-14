import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/api/client";
import { PlotlyChart } from "@/components/PlotlyChart";
import { useTheme } from "@/context/ThemeContext";

type BenchTab = "summary" | "axe1" | "axe2" | "axe3";

export function ValidationPage() {
  const { palette } = useTheme();
  const [tab, setTab] = useState<BenchTab>("summary");
  const { data: m, isLoading } = useQuery({
    queryKey: ["metrics"],
    queryFn: api.metrics,
    staleTime: Infinity,
  });

  if (isLoading || !m) {
    return <div className="card">Chargement…</div>;
  }

  const spectrum = m.pca.spectrum_top15;
  const covTypes = ["full", "diag", "tied"] as const;
  const covColors = { full: palette.emerald, diag: palette.blue, tied: palette.amber };
  const cv = m.validation.cv_benchmark;
  const fi = m.validation.feature_importance.slice(0, 12).reverse();
  const tb = m.team_styles.algorithm_benchmark;
  const liftObj = m.team_styles.role_lift_by_style;
  const styleKeys = Object.keys(liftObj);
  const roleKeys = styleKeys.length ? Object.keys(liftObj[styleKeys[0]]) : [];
  const fb = m.tactical_fit.benchmark;
  const opt = m.optimizations;

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Benchmarks & Validation</h1>
          <p>Comparaison des algorithmes testés sur chaque axe et validation hors-échantillon.</p>
        </div>
      </div>

      <div className="tab-bar" role="tablist">
        <button type="button" className={`tab-btn ${tab === "summary" ? "active" : ""}`} onClick={() => setTab("summary")}>
          Synthèse & Audit
        </button>
        <button type="button" className={`tab-btn ${tab === "axe1" ? "active" : ""}`} onClick={() => setTab("axe1")}>
          Axe 1 • Joueurs
        </button>
        <button type="button" className={`tab-btn ${tab === "axe2" ? "active" : ""}`} onClick={() => setTab("axe2")}>
          Axe 2 • Équipes
        </button>
        <button type="button" className={`tab-btn ${tab === "axe3" ? "active" : ""}`} onClick={() => setTab("axe3")}>
          Axe 3 • Recrutement
        </button>
      </div>

      {/* ONGLET 1 : SYNTHÈSE & AUDIT */}
      {tab === "summary" && (
        <>
          <div className="card" style={{ marginBottom: 18 }}>
            <div className="card-head">
              <div className="card-title">Récapitulatif des Modèles Retenus</div>
            </div>
            <div className="table-wrap">
              <table className="sci-table">
                <thead>
                  <tr>
                    <th>Axe</th>
                    <th>Algorithmes comparés</th>
                    <th>Choix retenu</th>
                    <th>Score clé</th>
                    <th>Justification</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td><strong>Réduction</strong></td>
                    <td>36 variables vs PCA</td>
                    <td><strong>PCA (7 axes)</strong></td>
                    <td className="mono">77,42 % var.</td>
                    <td>Accord exact Kaiser (λ &gt; 1) = Analyse Parallèle de Horn.</td>
                  </tr>
                  <tr>
                    <td><strong>Axe 1a — Postes</strong></td>
                    <td>GMM (3 cov.), K-Means, CAH</td>
                    <td><strong>GMM (full, K=9)</strong></td>
                    <td className="mono">BIC 284 946</td>
                    <td>Formes elliptiques + probabilités détectant les hybrides.</td>
                  </tr>
                  <tr>
                    <td><strong>Axe 1b — Valid.</strong></td>
                    <td>HistGB, LogReg, ET, RF</td>
                    <td><strong>HistGB (Calibré)</strong></td>
                    <td className="mono">91,48 % CV</td>
                    <td>97,71 % sur profils purs et Log-Loss réduit à 0,2296.</td>
                  </tr>
                  <tr>
                    <td><strong>Axe 2 — Équipes</strong></td>
                    <td>K-Means, Spectral, GMM, CAH, BIRCH</td>
                    <td><strong>K-Means (K=5)</strong></td>
                    <td className="mono">ARI 0,912</td>
                    <td>Meilleure stabilité bootstrap en 3D (score 99,3/100).</td>
                  </tr>
                  <tr>
                    <td><strong>Axe 3 — Fit</strong></td>
                    <td>7 modèles (5-fold GroupKFold)</td>
                    <td><strong>LogisticRegression</strong></td>
                    <td className="mono">AUC 0,820</td>
                    <td>Meilleure généralisation inter-clubs + SHAP analytique.</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          {opt && (
            <div className="grid-2">
              <div className="kpi-tile">
                <div className="kpi-label">Calibration (Temperature Scaling, T = {opt.calibration_and_parity.optimal_temperature})</div>
                <div className="kpi-value" style={{ color: "var(--emerald)" }}>
                  Log-Loss {opt.calibration_and_parity.hgb_raw.log_loss} → {opt.calibration_and_parity.hgb_calibrated.log_loss}
                </div>
                <div className="kpi-sub">
                  -{opt.calibration_and_parity.log_loss_reduction_pct} % de Log-Loss à Accuracy identique ({opt.calibration_and_parity.hgb_calibrated.accuracy_pct} %).
                </div>
              </div>

              <div className="kpi-tile">
                <div className="kpi-label">Backtest sur {opt.tactical_fit_optimization.temporal_transfer_backtest.n_real_transfers_evaluated} Transferts Réels (2024-25)</div>
                <div className="kpi-value" style={{ color: "var(--emerald)" }}>
                  {opt.tactical_fit_optimization.temporal_transfer_backtest.mean_fit_actual_new_club_pct} % (Lift {opt.tactical_fit_optimization.temporal_transfer_backtest.lift_vs_random_x}×)
                </div>
                <div className="kpi-sub">
                  Titulaires ≥ 1800 min : <strong>{opt.tactical_fit_optimization.temporal_transfer_backtest.mean_fit_high_minutes_1800plus_pct} %</strong> vs &lt; 1800 min :{" "}
                  {opt.tactical_fit_optimization.temporal_transfer_backtest.mean_fit_lower_minutes_pct} % (hasard : 20 %).
                </div>
              </div>

              <div className="kpi-tile">
                <div className="kpi-label">Défense Ajustée à la Possession (PAdj)</div>
                <div className="kpi-value" style={{ color: "var(--academic-blue)" }}>
                  |r| {opt.padj_defensive_stats.mean_abs_corr_raw} → {opt.padj_defensive_stats.mean_abs_corr_padj}
                </div>
                <div className="kpi-sub">
                  Biais de possession réduit de -{opt.padj_defensive_stats.bias_reduction_pct} % sur les actions sans ballon.
                </div>
              </div>

              <div className="kpi-tile">
                <div className="kpi-label">Shrinkage Empirical Bayes (Saison 2025-26)</div>
                <div className="kpi-value" style={{ color: "var(--amber)" }}>
                  {opt.empirical_bayes_shrinkage.raw_2526_hybrid_rate_pct} % → {opt.empirical_bayes_shrinkage.stabilized_2526_hybrid_rate_pct} %
                </div>
                <div className="kpi-sub">
                  Mesure l'effet du temps de jeu sur le taux d'hybrides (base historique : {opt.empirical_bayes_shrinkage.historical_hybrid_rate_pct} %).
                </div>
              </div>
            </div>
          )}
        </>
      )}

      {/* ONGLET 2 : AXE 1 */}
      {tab === "axe1" && (
        <>
          <div className="grid-2">
            <div className="card">
              <div className="card-head"><div className="card-title">Scree Plot PCA vs Horn (d* = 7)</div></div>
              <PlotlyChart
                height={330}
                data={[
                  {
                    type: "bar",
                    name: "Valeur propre λ",
                    x: spectrum.slice(0, 12).map((s) => s.pc),
                    y: spectrum.slice(0, 12).map((s) => s.eigenvalue),
                    marker: { color: spectrum.slice(0, 12).map((_, i) => (i < 7 ? palette.blue : palette.muted)) },
                  },
                  {
                    type: "scatter",
                    mode: "lines+markers",
                    name: "Seuil Horn (95%)",
                    x: spectrum.slice(0, 12).map((s) => s.pc),
                    y: spectrum.slice(0, 12).map((s) => s.horn_95pct),
                    line: { color: palette.rose, width: 2.2, dash: "dash" },
                  },
                ]}
                layout={{ yaxis: { title: "λ", gridcolor: palette.grid }, legend: { orientation: "h", y: -0.2 } }}
              />
            </div>

            <div className="card">
              <div className="card-head"><div className="card-title">Grille BIC GMM (↓ meilleur)</div></div>
              <PlotlyChart
                height={330}
                data={covTypes.map((ct) => {
                  const sub = m.clustering.gmm_grid.filter((r) => r.covariance_type === ct).sort((a, b) => a.k - b.k);
                  return {
                    type: "scatter",
                    mode: "lines+markers",
                    name: `GMM (${ct})`,
                    x: sub.map((r) => r.k),
                    y: sub.map((r) => r.bic),
                    line: { color: covColors[ct], width: ct === "full" ? 3 : 2 },
                  };
                })}
                layout={{
                  xaxis: { title: "K", dtick: 1, gridcolor: palette.grid },
                  yaxis: { title: "BIC", gridcolor: palette.grid },
                  legend: { orientation: "h", y: -0.2 },
                }}
              />
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-head"><div className="card-title">Validation Supervisée (5-fold CV)</div></div>
              <PlotlyChart
                height={350}
                data={[
                  {
                    type: "bar",
                    name: "Globale (%)",
                    x: cv.map((r) => r.model),
                    y: cv.map((r) => +(r.accuracy_mean * 100).toFixed(2)),
                    marker: { color: palette.blue },
                  },
                  {
                    type: "bar",
                    name: "Profils purs (%)",
                    x: cv.map((r) => r.model),
                    y: cv.map((r) => +(r.accuracy_pure_players * 100).toFixed(2)),
                    marker: { color: palette.emerald },
                  },
                ]}
                layout={{ barmode: "group", yaxis: { range: [80, 100], gridcolor: palette.grid }, legend: { orientation: "h", y: -0.22 } }}
              />
            </div>

            <div className="card">
              <div className="card-head"><div className="card-title">Matrice de Confusion — HistGB (%)</div></div>
              <PlotlyChart
                height={350}
                data={[
                  {
                    type: "heatmap",
                    z: m.validation.confusion_matrix_norm_pct,
                    x: m.validation.confusion_matrix_ordered_labels,
                    y: m.validation.confusion_matrix_ordered_labels,
                    text: m.validation.confusion_matrix_norm_pct.map((row) => row.map((v) => (v >= 1 ? `${v.toFixed(0)}%` : ""))),
                    texttemplate: "%{text}",
                    textfont: { size: 9.5 },
                    colorscale: "Blues",
                    reversescale: true,
                    zmin: 0,
                    zmax: 100,
                    colorbar: { title: "%", thickness: 11 },
                    hovertemplate: "Réel: %{y}<br>Prédit: %{x}<br><b>%{z:.1f}%</b><extra></extra>",
                  },
                ]}
                layout={{
                  margin: { t: 16, b: 82, l: 112, r: 14 },
                  xaxis: { tickangle: -30 },
                  yaxis: { autorange: "reversed" },
                }}
              />
            </div>
          </div>

          <div className="card">
            <div className="card-head"><div className="card-title">Top 12 Variables Discriminantes (Permutation Importance)</div></div>
            <PlotlyChart
              height={340}
              data={[
                {
                  type: "bar",
                  orientation: "h",
                  x: fi.map((f) => f.perm_importance),
                  y: fi.map((f) => f.label_fr || f.feature),
                  marker: { color: palette.blue },
                },
              ]}
              layout={{ margin: { t: 14, b: 38, l: 210, r: 20 }, xaxis: { title: "Importance moyenne", gridcolor: palette.grid } }}
            />
          </div>
        </>
      )}

      {/* ONGLET 3 : AXE 2 */}
      {tab === "axe2" && (
        <div className="grid-2">
          <div className="card">
            <div className="card-head"><div className="card-title">Score Composite des 5 Algorithmes (K = 5)</div></div>
            <PlotlyChart
              height={360}
              data={[
                {
                  type: "bar",
                  x: tb.map((r) => r.algorithm),
                  y: tb.map((r) => r.composite_score),
                  text: tb.map((r) => `${r.composite_score}`),
                  textposition: "outside",
                  marker: { color: tb.map((_, i) => (i === 0 ? palette.emerald : palette.blue)) },
                },
              ]}
              layout={{ yaxis: { title: "Score (/100)", range: [0, 114], gridcolor: palette.grid } }}
            />
          </div>

          <div className="card">
            <div className="card-head"><div className="card-title">Matrice Micro-Macro (Lift Postes × Styles)</div></div>
            <PlotlyChart
              height={360}
              data={[
                {
                  type: "heatmap",
                  z: styleKeys.map((sk) => roleKeys.map((rk) => +(liftObj[sk][rk] ?? 1).toFixed(2))),
                  x: roleKeys,
                  y: styleKeys,
                  colorscale: "RdBu",
                  reversescale: true,
                  zmid: 1,
                },
              ]}
              layout={{ margin: { t: 16, b: 80, l: 138, r: 14 }, xaxis: { tickangle: -28 } }}
            />
          </div>
        </div>
      )}

      {/* ONGLET 4 : AXE 3 */}
      {tab === "axe3" && (
        <div className="grid-2">
          <div className="card">
            <div className="card-head"><div className="card-title">ROC-AUC — 5-fold GroupKFold</div></div>
            <PlotlyChart
              height={360}
              data={[
                {
                  type: "bar",
                  orientation: "h",
                  x: [...fb].reverse().map((r) => r.roc_auc),
                  y: [...fb].reverse().map((r) => r.short_name),
                  marker: { color: [...fb].reverse().map((_, i, arr) => (i === arr.length - 1 ? palette.emerald : palette.blue)) },
                },
              ]}
              layout={{ margin: { t: 16, b: 36, l: 145, r: 16 }, xaxis: { range: [0.5, 0.88], gridcolor: palette.grid } }}
            />
          </div>

          <div className="card">
            <div className="card-head"><div className="card-title">Precision@10 (%)</div></div>
            <PlotlyChart
              height={360}
              data={[
                {
                  type: "bar",
                  orientation: "h",
                  x: [...fb].reverse().map((r) => r.precision_at_10),
                  y: [...fb].reverse().map((r) => r.short_name),
                  marker: { color: [...fb].reverse().map((_, i, arr) => (i === arr.length - 1 ? palette.amber : palette.blue)) },
                },
              ]}
              layout={{ margin: { t: 16, b: 36, l: 145, r: 16 }, xaxis: { range: [0, 80], gridcolor: palette.grid } }}
            />
          </div>
        </div>
      )}
    </>
  );
}
