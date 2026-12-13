import { useQuery } from "@tanstack/react-query";
import { api } from "@/api/client";
import { PlotlyChart } from "@/components/PlotlyChart";
import { useTheme } from "@/context/ThemeContext";

export function ValidationPage() {
  const { palette } = useTheme();
  const { data: m, isLoading } = useQuery({
    queryKey: ["metrics"],
    queryFn: api.metrics,
    staleTime: Infinity,
  });

  if (isLoading || !m) {
    return <div className="card">Chargement des benchmarks scientifiques…</div>;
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
          <div className="page-eyebrow">Validation Scientifique • Protocole Sans Fuite de Données</div>
          <h1>Benchmarks Multi-Algorithmes & Audit des Optimisations v2.1</h1>
          <p>
            Comparaison complète des modèles sur les 3 axes du projet, matrice de confusion, permutation importance,
            calibration Temperature Scaling, ajustement PAdj et backtest temporel sur 227 transferts réels.
          </p>
        </div>
        <span className="badge badge-blue mono">10 / 10 tests pytest OK</span>
      </div>

      {/* SECTION 1 — AXE 1 : PCA + GMM + CV */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-head">
          <div>
            <div className="card-title">Axe 1 — Réduction PCA (Kaiser = Horn = 7), Grille BIC GMM & Validation 5-fold CV</div>
            <div className="card-caption">
              77,42 % de variance sur 7 axes • GMM full (K=9) domine au BIC (284 946) • HistGradientBoosting atteint 91,48 % (97,71 % joueurs purs)
            </div>
          </div>
          <span className="badge badge-blue mono">GMM full + HistGB</span>
        </div>

        <div className="grid-2">
          <PlotlyChart
            height={340}
            data={[
              {
                type: "bar",
                name: "Valeur propre λ",
                x: spectrum.slice(0, 12).map((s) => s.pc),
                y: spectrum.slice(0, 12).map((s) => s.eigenvalue),
                marker: {
                  color: spectrum.slice(0, 12).map((_, i) => (i < 7 ? palette.blue : palette.muted)),
                },
              },
              {
                type: "scatter",
                mode: "lines+markers",
                name: "Seuil Horn (95e pct)",
                x: spectrum.slice(0, 12).map((s) => s.pc),
                y: spectrum.slice(0, 12).map((s) => s.horn_95pct),
                line: { color: palette.rose, width: 2.2, dash: "dash" },
              },
            ]}
            layout={{
              title: { text: "Scree Plot PCA vs Analyse Parallèle de Horn (d* = 7)", font: { size: 13 } },
              yaxis: { title: "Valeur propre λ", gridcolor: palette.grid },
              legend: { orientation: "h", y: -0.2 },
            }}
          />

          <PlotlyChart
            height={340}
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
              title: { text: "Sélection du Modèle GMM — Critère BIC (↓ meilleur)", font: { size: 13 } },
              xaxis: { title: "Nombre de rôles (K)", dtick: 1, gridcolor: palette.grid },
              yaxis: { title: "BIC", gridcolor: palette.grid },
              legend: { orientation: "h", y: -0.2 },
            }}
          />
        </div>

        <div className="grid-2">
          <PlotlyChart
            height={340}
            data={[
              {
                type: "bar",
                name: "Accuracy Globale (%)",
                x: cv.map((r) => r.model),
                y: cv.map((r) => +(r.accuracy_mean * 100).toFixed(2)),
                marker: { color: palette.blue },
              },
              {
                type: "bar",
                name: "Joueurs Purs (%)",
                x: cv.map((r) => r.model),
                y: cv.map((r) => +(r.accuracy_pure_players * 100).toFixed(2)),
                marker: { color: palette.emerald },
              },
            ]}
            layout={{
              barmode: "group",
              title: { text: "Benchmark 5-fold Stratified CV (4 Classifieurs)", font: { size: 13 } },
              yaxis: { title: "Accuracy (%)", range: [80, 100], gridcolor: palette.grid },
              legend: { orientation: "h", y: -0.22 },
            }}
          />

          <PlotlyChart
            height={340}
            data={[
              {
                type: "heatmap",
                z: m.validation.confusion_matrix_norm_pct,
                x: m.validation.confusion_matrix_ordered_labels,
                y: m.validation.confusion_matrix_ordered_labels,
                colorscale: "Blues",
                hovertemplate: "Réel: %{y}<br>Prédit: %{x}<br>%{z:.1f}%<extra></extra>",
              },
            ]}
            layout={{
              title: { text: "Matrice de Confusion Normalisée — HistGB (%)", font: { size: 13 } },
              margin: { t: 36, b: 78, l: 108, r: 16 },
              xaxis: { tickangle: -30 },
            }}
          />
        </div>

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
          layout={{
            title: { text: "Top 12 Variables Discriminantes (Permutation Importance 5-fold)", font: { size: 13 } },
            margin: { t: 36, b: 40, l: 210, r: 24 },
            xaxis: { title: "Baisse d'Accuracy par permutation", gridcolor: palette.grid },
          }}
        />
      </div>

      {/* SECTION 2 — AXES 2 & 3 */}
      <div className="grid-2">
        <div className="card">
          <div className="card-head">
            <div className="card-title">Axe 2 — Score Composite des 5 Algos Équipes</div>
            <span className="badge badge-emerald mono">K-Means 99,3/100</span>
          </div>
          <PlotlyChart
            height={320}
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
          <div className="card-head">
            <div className="card-title">Matrice Micro-Macro (Lift Rôles × Styles Équipes)</div>
            <span className="badge badge-neutral mono">Lift &gt; 1 = sur-représenté</span>
          </div>
          <PlotlyChart
            height={320}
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
            layout={{ margin: { t: 18, b: 78, l: 138, r: 14 }, xaxis: { tickangle: -28 } }}
          />
        </div>
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-head">
          <div className="card-title">Axe 3 — Benchmark des 7 Algorithmes Tactical Fit (5-fold GroupKFold)</div>
          <span className="badge badge-amber mono">LogisticRegression : AUC 0,820 • P@10 70,0 %</span>
        </div>
        <div className="grid-2" style={{ marginBottom: 0 }}>
          <PlotlyChart
            height={310}
            data={[
              {
                type: "bar",
                orientation: "h",
                x: [...fb].reverse().map((r) => r.roc_auc),
                y: [...fb].reverse().map((r) => r.short_name),
                marker: { color: [...fb].reverse().map((_, i, arr) => (i === arr.length - 1 ? palette.emerald : palette.blue)) },
              },
            ]}
            layout={{
              title: { text: "ROC-AUC (5-fold GroupKFold)", font: { size: 13 } },
              margin: { t: 34, b: 36, l: 145, r: 16 },
              xaxis: { range: [0.5, 0.88], gridcolor: palette.grid },
            }}
          />
          <PlotlyChart
            height={310}
            data={[
              {
                type: "bar",
                orientation: "h",
                x: [...fb].reverse().map((r) => r.precision_at_10),
                y: [...fb].reverse().map((r) => r.short_name),
                marker: { color: [...fb].reverse().map((_, i, arr) => (i === arr.length - 1 ? palette.amber : palette.blue)) },
              },
            ]}
            layout={{
              title: { text: "Precision@10 (%)", font: { size: 13 } },
              margin: { t: 34, b: 36, l: 145, r: 16 },
              xaxis: { range: [0, 80], gridcolor: palette.grid },
            }}
          />
        </div>
      </div>

      {/* SECTION 3 — AUDIT OPTIMISATIONS v2.1 */}
      {opt && (
        <div className="card">
          <div className="card-head">
            <div>
              <div className="card-title">Audit Scientifique des Optimisations ML v2.1</div>
              <div className="card-caption">Gains quantifiés hors-échantillon : calibration, biais de possession, shrinkage et vrais transferts</div>
            </div>
            <span className="badge badge-emerald mono">v{opt.version} vérifié</span>
          </div>
          <div className="grid-2" style={{ marginBottom: 0 }}>
            <div className="kpi-tile">
              <div className="kpi-label">1. Temperature Scaling (HistGB, T = {opt.calibration_and_parity.optimal_temperature})</div>
              <div className="kpi-value" style={{ color: "var(--emerald)" }}>
                Log-Loss {opt.calibration_and_parity.hgb_raw.log_loss} → {opt.calibration_and_parity.hgb_calibrated.log_loss}
              </div>
              <div className="kpi-sub">
                Réduction de <strong>{opt.calibration_and_parity.log_loss_reduction_pct} %</strong> • Accuracy préservée (
                {opt.calibration_and_parity.hgb_calibrated.accuracy_pct} %) • Brier {opt.calibration_and_parity.hgb_raw.brier_score} →{" "}
                {opt.calibration_and_parity.hgb_calibrated.brier_score}.
              </div>
            </div>

            <div className="kpi-tile">
              <div className="kpi-label">2. Backtest Temporel ({opt.tactical_fit_optimization.temporal_transfer_backtest.n_real_transfers_evaluated} Vrais Transferts 2024-25)</div>
              <div className="kpi-value" style={{ color: "var(--emerald)" }}>
                {opt.tactical_fit_optimization.temporal_transfer_backtest.mean_fit_actual_new_club_pct} % (Lift{" "}
                {opt.tactical_fit_optimization.temporal_transfer_backtest.lift_vs_random_x}×)
              </div>
              <div className="kpi-sub">
                Entraîné strictement ≤ 2023-24 • Titulaires ≥ 1800 min :{" "}
                <strong>{opt.tactical_fit_optimization.temporal_transfer_backtest.mean_fit_high_minutes_1800plus_pct} %</strong> vs &lt; 1800 min :{" "}
                {opt.tactical_fit_optimization.temporal_transfer_backtest.mean_fit_lower_minutes_pct} % (hasard : 20 %).
              </div>
            </div>

            <div className="kpi-tile">
              <div className="kpi-label">3. Possession-Adjusted Defense (PAdj Sigmoïde StatsBomb)</div>
              <div className="kpi-value" style={{ color: "var(--academic-blue)" }}>
                |r| {opt.padj_defensive_stats.mean_abs_corr_raw} → {opt.padj_defensive_stats.mean_abs_corr_padj} (-{opt.padj_defensive_stats.bias_reduction_pct} %)
              </div>
              <div className="kpi-sub">
                Neutralisation du biais de possession sur les 4 vraies actions défensives sans ballon (Dégagements, Blocs, Tacles déf., Interceptions).
              </div>
            </div>

            <div className="kpi-tile">
              <div className="kpi-label">4. Empirical Bayes Shrinkage (Drift Saison 2025-26)</div>
              <div className="kpi-value" style={{ color: "var(--amber)" }}>
                {opt.empirical_bayes_shrinkage.raw_2526_hybrid_rate_pct} % → {opt.empirical_bayes_shrinkage.stabilized_2526_hybrid_rate_pct} %
              </div>
              <div className="kpi-sub">
                Quantifie l'effet du volume de minutes sur le taux d'hybrides 2025-26 (référence historique 2017–2025 :{" "}
                {opt.empirical_bayes_shrinkage.historical_hybrid_rate_pct} %).
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
