import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/api/client";
import { PlotlyChart } from "@/components/PlotlyChart";
import { useTheme } from "@/context/ThemeContext";

export function ScoutingPage() {
  const { palette } = useTheme();
  const [searchParams] = useSearchParams();
  const { data: overview } = useQuery({ queryKey: ["overview"], queryFn: api.overview, staleTime: Infinity });
  const { data: metrics } = useQuery({ queryKey: ["metrics"], queryFn: api.metrics, staleTime: Infinity });

  const [squad, setSquad] = useState(searchParams.get("squad") || "Arsenal");
  const [season, setSeason] = useState(searchParams.get("season") || "2526");
  const [roleId, setRoleId] = useState("5");
  const [maxAge, setMaxAge] = useState("26");
  const [maxBudget, setMaxBudget] = useState("");
  const [foot, setFoot] = useState("ALL");
  const [comp, setComp] = useState("ALL");
  const [minMin, setMinMin] = useState("900");
  const [algorithm, setAlgorithm] = useState("logreg_hybrid");
  const [sortMode, setSortMode] = useState("fit");
  const [selectedRank, setSelectedRank] = useState(1);

  useEffect(() => {
    const sq = searchParams.get("squad");
    const sn = searchParams.get("season");
    if (sq) setSquad(sq);
    if (sn) setSeason(sn);
  }, [searchParams]);

  const { data: res, isError, error } = useQuery({
    queryKey: ["scouting", squad, season, roleId, maxAge, maxBudget, foot, comp, minMin, algorithm, sortMode],
    queryFn: () =>
      api.recommend({
        squad,
        season,
        role_id: roleId,
        max_age: maxAge || undefined,
        max_budget_m: maxBudget || undefined,
        foot_filter: foot,
        comp_filter: comp,
        min_minutes: minMin || 900,
        algorithm,
        sort_mode: sortMode,
        top_n: 12,
      }),
    retry: false,
  });

  useEffect(() => {
    setSelectedRank(1);
  }, [res]);

  if (!overview) return <div className="card">Chargement…</div>;

  const selectedRec =
    res?.recommendations.find((r) => r.rank === selectedRank) ?? res?.recommendations[0] ?? null;
  const fitBench = metrics?.tactical_fit?.benchmark ?? [];

  return (
    <>
      <div className="page-head">
        <div>
          <div className="page-eyebrow">Axe 3 • Recrutement Supervisé, Explicabilité SHAP & Mode Moneyball</div>
          <h1>Adéquation Tactique Joueur ↔ Équipe (Tactical Fit)</h1>
          <p>
            Classe les joueurs compatibles avec le style de jeu d'un club cible via LogisticRegression Style-Affinity
            (poids optimisés en 5-fold GroupKFold), enrichi par les contributions SHAP exactes et Transfermarkt.
          </p>
        </div>
        <span className="badge badge-amber mono">ROC-AUC 0,820 • P@10 70,0 %</span>
      </div>

      <div className="toolbar">
        <div className="field" style={{ minWidth: 155 }}>
          <label>Équipe Cible</label>
          <select value={squad} onChange={(e) => setSquad(e.target.value)}>
            {overview.squads.map((q) => <option key={q} value={q}>{q}</option>)}
          </select>
        </div>
        <div className="field" style={{ minWidth: 110 }}>
          <label>Saison</label>
          <select value={season} onChange={(e) => setSeason(e.target.value)}>
            {overview.seasons.map((s) => <option key={s.Season} value={s.Season}>{s.Season_Label}</option>)}
          </select>
        </div>
        <div className="field" style={{ minWidth: 185 }}>
          <label>Rôle Recherché</label>
          <select value={roleId} onChange={(e) => setRoleId(e.target.value)}>
            <option value="-1">Tous les rôles</option>
            {overview.roles.map((r) => <option key={r.cluster_id} value={r.cluster_id}>{r.name}</option>)}
          </select>
        </div>
        <div className="field" style={{ minWidth: 80 }}>
          <label>Âge Max</label>
          <input type="number" min={17} max={40} value={maxAge} onChange={(e) => setMaxAge(e.target.value)} />
        </div>
        <div className="field" style={{ minWidth: 105 }}>
          <label>Budget Max (M€)</label>
          <input type="number" min={1} max={250} step={5} placeholder="Illimité" value={maxBudget} onChange={(e) => setMaxBudget(e.target.value)} />
        </div>
        <div className="field" style={{ minWidth: 105 }}>
          <label>Pied Fort</label>
          <select value={foot} onChange={(e) => setFoot(e.target.value)}>
            <option value="ALL">Tous</option>
            <option value="right">Droitier</option>
            <option value="left">Gaucher</option>
            <option value="both">Ambidextre</option>
          </select>
        </div>
        <div className="field">
          <label>Vivier Ligue</label>
          <select value={comp} onChange={(e) => setComp(e.target.value)}>
            <option value="ALL">Tout le Top 5</option>
            {overview.comps.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <div className="field" style={{ minWidth: 92 }}>
          <label>Min. Minutes</label>
          <input type="number" min={600} max={3000} step={100} value={minMin} onChange={(e) => setMinMin(e.target.value)} />
        </div>
        <div className="field" style={{ minWidth: 185 }}>
          <label>Algorithme ML</label>
          <select value={algorithm} onChange={(e) => setAlgorithm(e.target.value)}>
            <option value="logreg_hybrid">Hybride Optimal (GroupKFold)</option>
            <option value="logreg">LogisticRegression (AUC 0,820)</option>
            <option value="kernel">Kernel 36D Pondéré (FI)</option>
            <option value="knn">k-NN Cosinus (Baseline)</option>
          </select>
        </div>
        <div className="field" style={{ minWidth: 150 }}>
          <label>Classement</label>
          <select value={sortMode} onChange={(e) => setSortMode(e.target.value)}>
            <option value="fit">Meilleur Fit Tactique</option>
            <option value="moneyball">Mode Moneyball (ROI)</option>
          </select>
        </div>
      </div>

      {isError && (
        <div className="callout" style={{ marginBottom: 16, borderLeftColor: "var(--rose)", background: "var(--rose-soft)" }}>
          <strong>Club indisponible sur cette saison :</strong> {(error as Error).message} — sélectionne une autre saison pour {squad}.
        </div>
      )}

      {res && (
        <>
          {/* Bannière club cible */}
          <div className="card" style={{ marginBottom: 18 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 14 }}>
              <div>
                <div style={{ fontSize: 11, fontWeight: 700, textTransform: "uppercase", color: "var(--academic-blue)" }}>
                  Club Cible • {res.team.comp}
                </div>
                <h2 style={{ fontSize: 21, margin: "2px 0" }}>
                  {res.team.squad} <span style={{ color: "var(--ink-muted)", fontWeight: 400 }}>({res.team.season_label})</span>
                </h2>
                <div style={{ fontSize: 13, color: "var(--ink-secondary)" }}>
                  Philosophie K-Means : <strong>{res.team.style_name}</strong>
                </div>
              </div>
              <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                <div className="kpi-tile" style={{ padding: "8px 14px" }}>
                  <div className="kpi-label">Possession</div>
                  <div className="mono" style={{ fontSize: 16, fontWeight: 700 }}>{res.team.possession_100}/100</div>
                </div>
                <div className="kpi-tile" style={{ padding: "8px 14px" }}>
                  <div className="kpi-label">Pressing Haut</div>
                  <div className="mono" style={{ fontSize: 16, fontWeight: 700 }}>{res.team.pressing_haut_100}/100</div>
                </div>
                <div className="kpi-tile" style={{ padding: "8px 14px" }}>
                  <div className="kpi-label">Verticalité</div>
                  <div className="mono" style={{ fontSize: 16, fontWeight: 700 }}>{res.team.verticalite_100}/100</div>
                </div>
              </div>
            </div>
          </div>

          {/* Liste recrues + Radar & SHAP */}
          <div className="grid-side-main">
            <div className="card">
              <div className="card-head">
                <div className="card-title">Top Recrues Compatibles</div>
                <span className="badge badge-neutral mono">{res.candidates_evaluated} candidats</span>
              </div>
              {res.recommendations.length === 0 ? (
                <p style={{ color: "var(--ink-muted)", fontSize: 13 }}>
                  Aucun candidat ne vérifie tous ces filtres. Assouplis le budget ou les minutes minimales.
                </p>
              ) : (
                <div className="rec-list">
                  {res.recommendations.map((r) => (
                    <div
                      key={`${r.player_idx}-${r.rank}`}
                      className={`rec-row ${selectedRec?.rank === r.rank ? "active" : ""}`}
                      onClick={() => setSelectedRank(r.rank)}
                    >
                      <div className="mono" style={{ fontWeight: 700, color: "var(--ink-muted)" }}>#{r.rank}</div>
                      <div>
                        <div style={{ fontWeight: 700, fontSize: 13.5 }}>{r.player}</div>
                        <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                          {r.squad} ({r.season_label}) • {r.age ?? "—"} ans • {r.role_short}
                        </div>
                      </div>
                      <div style={{ textAlign: "right" }}>
                        <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: "var(--emerald)" }}>
                          {res.sort_mode === "moneyball" ? r.moneyball_score : r.tactical_fit_score}%
                        </div>
                        <div className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                          {r.market_value_m !== null ? `${r.market_value_m} M€` : "Prix N/A"}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-head">
                <div className="card-title">
                  {selectedRec ? `${selectedRec.player} vs Prototype ${res.team.squad}` : "Adéquation Tactique"}
                </div>
                {selectedRec && (
                  <span className="badge badge-emerald mono">
                    Fit {selectedRec.tactical_fit_score}% • ROI {selectedRec.moneyball_score}
                  </span>
                )}
              </div>

              {selectedRec && (
                <>
                  <PlotlyChart
                    height={310}
                    data={[
                      {
                        type: "scatterpolar",
                        name: `${selectedRec.player} (${selectedRec.squad})`,
                        r: [...selectedRec.radar.z_values, selectedRec.radar.z_values[0]],
                        theta: [...selectedRec.radar.labels, selectedRec.radar.labels[0]],
                        fill: "toself",
                        fillcolor: "rgba(4,120,87,0.18)",
                        line: { color: "#047857", width: 2.3 },
                      },
                      ...(res.prototype_radar_z && res.prototype_radar_z.length === selectedRec.radar.labels.length
                        ? [
                            {
                              type: "scatterpolar",
                              name: `Prototype ${res.team.squad}`,
                              r: [...res.prototype_radar_z, res.prototype_radar_z[0]],
                              theta: [...selectedRec.radar.labels, selectedRec.radar.labels[0]],
                              fill: "toself",
                              fillcolor: "rgba(30,58,138,0.12)",
                              line: { color: "#1e3a8a", width: 2, dash: "dot" },
                            },
                          ]
                        : []),
                    ]}
                    layout={{
                      margin: { t: 24, b: 36, l: 42, r: 42 },
                      legend: { orientation: "h", y: -0.16 },
                      polar: {
                        bgcolor: "rgba(0,0,0,0)",
                        radialaxis: { visible: true, range: [-2, 3], gridcolor: palette.grid },
                        angularaxis: { gridcolor: palette.grid },
                      },
                    }}
                  />

                  {/* Explicabilité SHAP individuelle */}
                  <div style={{ borderTop: "1px solid var(--border)", paddingTop: 12, marginTop: 8 }}>
                    <div style={{ fontSize: 11, fontWeight: 700, textTransform: "uppercase", color: "var(--ink-muted)", marginBottom: 8 }}>
                      Explicabilité SHAP Analytique — Contributions Exactes au Style ({res.team.style_short})
                    </div>
                    <div className="grid-2" style={{ gap: 10, marginBottom: 0 }}>
                      <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                        <div style={{ fontSize: 11, fontWeight: 700, color: "var(--emerald)" }}>Facteurs d'Adéquation (+)</div>
                        {selectedRec.shap_explanation.top_positive.map((it) => (
                          <div
                            key={it.feature}
                            style={{
                              display: "flex",
                              justifyContent: "space-between",
                              padding: "5px 9px",
                              borderRadius: 6,
                              background: "var(--emerald-soft)",
                              fontSize: 12,
                            }}
                          >
                            <span>{it.label}</span>
                            <strong className="mono" style={{ color: "var(--emerald)" }}>+{it.impact_pct}%</strong>
                          </div>
                        ))}
                      </div>
                      <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                        <div style={{ fontSize: 11, fontWeight: 700, color: "var(--rose)" }}>Points de Vigilance (−)</div>
                        {selectedRec.shap_explanation.top_negative.length > 0 ? (
                          selectedRec.shap_explanation.top_negative.map((it) => (
                            <div
                              key={it.feature}
                              style={{
                                display: "flex",
                                justifyContent: "space-between",
                                padding: "5px 9px",
                                borderRadius: 6,
                                background: "var(--rose-soft)",
                                fontSize: 12,
                              }}
                            >
                              <span>{it.label}</span>
                              <strong className="mono" style={{ color: "var(--rose)" }}>{it.impact_pct}%</strong>
                            </div>
                          ))
                        ) : (
                          <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>Aucun écart négatif majeur</span>
                        )}
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>

          {/* Carte Moneyball */}
          {res.moneyball_scatter.length > 0 && (
            <div className="card" style={{ marginBottom: 18 }}>
              <div className="card-head">
                <div>
                  <div className="card-title">Matrice Moneyball — Fit Tactique (%) vs Valeur Transfermarkt (M€)</div>
                  <div className="card-caption">Zone optimale (haut-gauche) : compatibilité tactique maximale à coût maîtrisé</div>
                </div>
                <span className="badge badge-emerald mono">Base Transfermarkt 97,5 %</span>
              </div>
              <PlotlyChart
                height={340}
                data={[
                  {
                    type: "scatter",
                    mode: "markers+text",
                    x: res.moneyball_scatter.map((p) => p.mv),
                    y: res.moneyball_scatter.map((p) => p.fit),
                    text: res.moneyball_scatter.map((p, i) => (i < 10 ? p.player : "")),
                    textposition: "top center",
                    textfont: { size: 10 },
                    hovertext: res.moneyball_scatter.map(
                      (p) => `<b>${p.player}</b> (${p.squad})<br>Fit: ${p.fit}% • Prix: ${p.mv} M€ • ROI: ${p.moneyball}`
                    ),
                    hoverinfo: "text",
                    marker: {
                      size: res.moneyball_scatter.map((p) => Math.max(8, Math.min(20, p.moneyball / 4.2))),
                      color: res.moneyball_scatter.map((p) => p.moneyball),
                      colorscale: "Viridis",
                      showscale: true,
                      colorbar: { title: "ROI", thickness: 12 },
                    },
                  },
                ]}
                layout={{
                  margin: { t: 20, b: 46, l: 52, r: 22 },
                  xaxis: { title: "Valeur Marchande Transfermarkt (M€)", gridcolor: palette.grid },
                  yaxis: { title: "Score Tactical Fit (%)", gridcolor: palette.grid },
                }}
              />
            </div>
          )}
        </>
      )}

      {/* Benchmark 7 algorithmes */}
      <div className="card">
        <div className="card-head">
          <div>
            <div className="card-title">Benchmark des 7 Algorithmes de Recommandation (5-fold GroupKFold par club)</div>
            <div className="card-caption">Validation stricte hors-club : aucun joueur du club évalué n'apparaît dans l'entraînement</div>
          </div>
          <span className="badge badge-amber mono">Gagnant : LogisticRegression (AUC 0,820)</span>
        </div>
        <div className="table-wrap">
          <table className="sci-table">
            <thead>
              <tr>
                <th>Algorithme</th>
                <th>Famille</th>
                <th style={{ textAlign: "right" }}>ROC-AUC (↑)</th>
                <th style={{ textAlign: "right" }}>Precision@10</th>
                <th style={{ textAlign: "right" }}>NDCG@10</th>
                <th style={{ textAlign: "right" }}>Gap σ (↑)</th>
                <th style={{ textAlign: "right" }}>Temps</th>
              </tr>
            </thead>
            <tbody>
              {fitBench.map((r, i) => (
                <tr key={r.algorithm} className={i === 0 ? "row-best" : ""}>
                  <td>
                    <strong>{r.algorithm}</strong>{" "}
                    {i === 0 && <span className="badge badge-emerald" style={{ marginLeft: 6 }}>Retenu</span>}
                  </td>
                  <td style={{ color: "var(--ink-muted)" }}>{r.family}</td>
                  <td className="mono" style={{ textAlign: "right", fontWeight: 700 }}>{r.roc_auc.toFixed(4)}</td>
                  <td className="mono" style={{ textAlign: "right" }}>{r.precision_at_10.toFixed(2)} %</td>
                  <td className="mono" style={{ textAlign: "right" }}>{r.ndcg_at_10.toFixed(4)}</td>
                  <td className="mono" style={{ textAlign: "right" }}>+{r.separation_gap_sigma.toFixed(3)}σ</td>
                  <td className="mono" style={{ textAlign: "right" }}>{r.time_sec.toFixed(2)} s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
