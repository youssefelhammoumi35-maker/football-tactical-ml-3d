import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/api/client";
import { PlotlyChart } from "@/components/PlotlyChart";
import { useTheme } from "@/context/ThemeContext";
import type { OverviewResponse, PlayerRecord, PredictRoleResponse } from "@/types/api";

type SubTab = "simulator" | "galaxy";

export function PlayersPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialTab: SubTab = searchParams.get("tab") === "galaxy" ? "galaxy" : "simulator";
  const [tab, setTab] = useState<SubTab>(initialTab);
  const urlPlayerIdx = searchParams.get("player") ? Number(searchParams.get("player")) : null;

  const { data: overview } = useQuery({
    queryKey: ["overview"],
    queryFn: api.overview,
    staleTime: Infinity,
  });

  useEffect(() => {
    const t = searchParams.get("tab");
    if (t === "simulator" || t === "galaxy") {
      setTab(t);
    }
  }, [searchParams]);

  if (!overview) return <div className="card">Chargement…</div>;

  const changeTab = (next: SubTab) => {
    setTab(next);
    setSearchParams(next === "simulator" ? {} : { tab: next });
  };

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Axe 1 — Profilage des Joueurs</h1>
          <p>Prédiction de poste en temps réel et exploration PCA 3D des 9 rôles GMM.</p>
        </div>
      </div>

      <div className="tab-bar" role="tablist">
        <button type="button" className={`tab-btn ${tab === "simulator" ? "active" : ""}`} onClick={() => changeTab("simulator")}>
          Simulateur de Poste
        </button>
        <button type="button" className={`tab-btn ${tab === "galaxy" ? "active" : ""}`} onClick={() => changeTab("galaxy")}>
          Galaxie PCA 3D
        </button>
      </div>

      {tab === "simulator" && <SimulatorSubView overview={overview} />}
      {tab === "galaxy" && <GalaxySubView overview={overview} initialPlayerIdx={urlPlayerIdx} />}
    </>
  );
}

/* ── 1. SIMULATEUR DE POSTE ──────────────────────────────────────────────── */
function SimulatorSubView({ overview }: { overview: OverviewResponse }) {
  const { palette } = useTheme();
  const [selectedPreset, setSelectedPreset] = useState("");
  const [features, setFeatures] = useState<Record<string, number>>(() => {
    const init: Record<string, number> = {};
    overview.simulator_sliders.forEach((s) => {
      init[s.key] = s.median;
    });
    return init;
  });
  const [pred, setPred] = useState<PredictRoleResponse | null>(null);

  useEffect(() => {
    const timer = setTimeout(() => {
      api.predictRole(features).then(setPred).catch(console.error);
    }, 100);
    return () => clearTimeout(timer);
  }, [features]);

  const applyPreset = (name: string) => {
    setSelectedPreset(name);
    if (!name) {
      const meds: Record<string, number> = {};
      overview.simulator_sliders.forEach((s) => (meds[s.key] = s.median));
      setFeatures(meds);
      return;
    }
    const vals = overview.simulator_presets[name];
    if (vals) setFeatures((prev) => ({ ...prev, ...vals }));
  };

  return (
    <div className="grid-2">
      <div className="card">
        <div className="card-head">
          <div className="card-title">Statistiques Per 90</div>
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <select
              value={selectedPreset}
              onChange={(e) => applyPreset(e.target.value)}
              style={{
                height: 32,
                padding: "0 10px",
                borderRadius: 6,
                border: "1px solid var(--border-strong)",
                background: "var(--bg-input)",
                color: "var(--ink-primary)",
                fontSize: 12.5,
              }}
            >
              <option value="">Profil médian (Top 5)</option>
              {Object.keys(overview.simulator_presets).map((name) => (
                <option key={name} value={name}>{name}</option>
              ))}
            </select>
            <button type="button" className="btn btn-ghost" onClick={() => applyPreset("")}>
              Réinitialiser
            </button>
          </div>
        </div>

        <div className="sliders-grid">
          {overview.simulator_sliders.map((s) => (
            <div key={s.key} className="slider-box">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 4 }}>
                <span style={{ fontSize: 12.2, fontWeight: 600 }}>{s.label}</span>
                <span className="mono" style={{ fontSize: 12.5, fontWeight: 700, color: "var(--academic-blue)" }}>
                  {(features[s.key] ?? s.median).toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={s.min}
                max={s.max}
                step={s.step}
                value={features[s.key] ?? s.median}
                onChange={(e) => {
                  setSelectedPreset("");
                  setFeatures((prev) => ({ ...prev, [s.key]: parseFloat(e.target.value) }));
                }}
              />
            </div>
          ))}
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <div className="card-title">Poste Prédit</div>
          {pred && (
            <span className={`badge ${pred.is_hybrid ? "badge-amber" : "badge-emerald"}`}>
              {pred.is_hybrid ? "Profil hybride" : "Profil pur"}
            </span>
          )}
        </div>

        {pred && (
          <>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                padding: "13px 15px",
                borderRadius: 9,
                background: "var(--bg-subtle)",
                borderLeft: `4px solid ${pred.role_color}`,
                marginBottom: 14,
              }}
            >
              <div>
                <div style={{ fontFamily: "var(--font-serif)", fontSize: 19, fontWeight: 700 }}>
                  {pred.role_name}
                </div>
                <div style={{ fontSize: 12.2, color: "var(--ink-secondary)", marginTop: 2 }}>
                  2e poste probable : <strong>{pred.role_secondaire_short}</strong> ({pred.prob_secondaire}%)
                </div>
              </div>
              <div className="mono" style={{ fontSize: 26, fontWeight: 700, color: pred.role_color }}>
                {pred.prob_principal}%
              </div>
            </div>

            {/* Vote des 3 modèles */}
            <div className="grid-3" style={{ gap: 8, marginBottom: 14 }}>
              {pred.model_votes.map((v) => (
                <div
                  key={v.model}
                  style={{
                    padding: "9px 11px",
                    borderRadius: 8,
                    background: "var(--bg-subtle)",
                    border: "1px solid var(--border)",
                  }}
                >
                  <div style={{ fontSize: 10.5, fontWeight: 600, color: "var(--ink-muted)" }}>
                    {v.model.split("—")[0].trim()}
                  </div>
                  <div style={{ fontSize: 13, fontWeight: 700, marginTop: 2 }}>{v.role_short}</div>
                  <div className="mono" style={{ fontSize: 11.5, fontWeight: 700, color: "var(--academic-blue)", marginTop: 2 }}>
                    {v.confidence_pct} %
                  </div>
                </div>
              ))}
            </div>

            <div className="prob-stack" style={{ marginBottom: 12 }}>
              {pred.probabilities.slice(0, 5).map((p) => (
                <div key={p.cluster_id} className="prob-row">
                  <span className="prob-label">{p.role_short}</span>
                  <div className="prob-track">
                    <div className="prob-fill" style={{ width: `${p.prob_pct}%`, background: p.color }} />
                  </div>
                  <span className="prob-pct">{p.prob_pct}%</span>
                </div>
              ))}
            </div>

            <PlotlyChart
              height={230}
              data={[
                {
                  type: "scatterpolar",
                  r: [...pred.radar.z_values, pred.radar.z_values[0]],
                  theta: [...pred.radar.labels, pred.radar.labels[0]],
                  fill: "toself",
                  fillcolor: "rgba(30,58,138,0.14)",
                  line: { color: pred.role_color, width: 2.2 },
                },
              ]}
              layout={{
                margin: { t: 20, b: 20, l: 38, r: 38 },
                polar: {
                  bgcolor: "rgba(0,0,0,0)",
                  radialaxis: { visible: true, range: [-2.2, 3], gridcolor: palette.grid, tickfont: { size: 9 } },
                  angularaxis: { gridcolor: palette.grid, tickfont: { size: 10, color: palette.text } },
                },
                showlegend: false,
              }}
              config={{ displayModeBar: false }}
            />

            <div style={{ marginTop: 10 }}>
              <div style={{ fontSize: 11, fontWeight: 700, textTransform: "uppercase", color: "var(--ink-muted)", marginBottom: 6 }}>
                Joueurs les plus proches
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                {pred.similar_players.map((s) => (
                  <span key={s.player_idx} className="badge badge-neutral">
                    {s.player} ({s.squad}) <strong className="mono" style={{ color: "var(--emerald)" }}>{s.similarity_pct}%</strong>
                  </span>
                ))}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

/* ── 2. GALAXIE PCA 3D ───────────────────────────────────────────────────── */
function GalaxySubView({
  overview,
  initialPlayerIdx,
}: {
  overview: OverviewResponse;
  initialPlayerIdx: number | null;
}) {
  const { palette } = useTheme();
  const [comp, setComp] = useState("ALL");
  const [season, setSeason] = useState(String(overview.seasons[0]?.Season ?? 2526));
  const [roleId, setRoleId] = useState("-1");
  const [onlyHybrids, setOnlyHybrids] = useState(false);
  const [search, setSearch] = useState("");
  const [colorMode, setColorMode] = useState<"role" | "entropy">("role");
  const [selectedIdx, setSelectedIdx] = useState<number | null>(initialPlayerIdx);

  useEffect(() => {
    if (initialPlayerIdx !== null) setSelectedIdx(initialPlayerIdx);
  }, [initialPlayerIdx]);

  const { data: listData } = useQuery({
    queryKey: ["galaxy", comp, season, roleId, onlyHybrids, search],
    queryFn: () =>
      api.players({
        comp,
        season,
        role_id: roleId,
        only_hybrids: onlyHybrids,
        search,
        limit: 4000,
      }),
  });

  // Quand on tape une recherche, réinitialiser le clic précédent pour afficher immédiatement le joueur cherché
  useEffect(() => {
    if (search.trim().length >= 2) {
      setSelectedIdx(null);
    }
  }, [search]);

  const activeIdx = selectedIdx ?? listData?.players[0]?.idx ?? null;

  const { data: detail } = useQuery({
    queryKey: ["player-detail", activeIdx],
    queryFn: () => api.playerDetail(activeIdx!),
    enabled: activeIdx !== null,
  });

  const traces = useMemo(() => {
    const players = listData?.players ?? [];
    if (!players.length) return [];
    if (colorMode === "entropy") {
      return [
        {
          type: "scatter3d",
          mode: "markers",
          x: players.map((p) => p.pc1),
          y: players.map((p) => p.pc2),
          z: players.map((p) => p.pc3),
          customdata: players.map((p) => p.idx),
          text: players.map(
            (p) => `<b>${p.player}</b> (${p.squad} ${p.season_label})<br>${p.role_short} (${p.prob_principal}%)`
          ),
          hoverinfo: "text",
          marker: {
            size: 4.5,
            color: players.map((p) => p.entropy),
            colorscale: "Viridis",
            opacity: 0.85,
            colorbar: { title: "Entropie", thickness: 12 },
          },
        },
      ];
    }
    const byRole = new Map<number, PlayerRecord[]>();
    players.forEach((p) => {
      const arr = byRole.get(p.cluster_id) ?? [];
      arr.push(p);
      byRole.set(p.cluster_id, arr);
    });
    return overview.roles
      .map((r) => {
        const grp = byRole.get(r.cluster_id) ?? [];
        if (!grp.length) return null;
        return {
          type: "scatter3d",
          mode: "markers",
          name: r.short,
          x: grp.map((p) => p.pc1),
          y: grp.map((p) => p.pc2),
          z: grp.map((p) => p.pc3),
          customdata: grp.map((p) => p.idx),
          text: grp.map(
            (p) =>
              `<b>${p.player}</b> (${p.squad} • ${p.season_label})<br>${p.role_short} (${p.prob_principal}%)${p.market_value_m ? `<br>${p.market_value_m} M€` : ""}`
          ),
          hoverinfo: "text",
          marker: { size: 4.2, color: r.color, opacity: 0.85 },
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
  }, [listData, colorMode, overview.roles]);

  return (
    <>
      <div className="toolbar">
        <div className="field">
          <label>Championnat</label>
          <select value={comp} onChange={(e) => setComp(e.target.value)}>
            <option value="ALL">Tous</option>
            {overview.comps.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <div className="field">
          <label>Saison</label>
          <select value={season} onChange={(e) => setSeason(e.target.value)}>
            <option value="0">Toutes (9)</option>
            {overview.seasons.map((s) => <option key={s.Season} value={s.Season}>{s.Season_Label}</option>)}
          </select>
        </div>
        <div className="field">
          <label>Poste</label>
          <select value={roleId} onChange={(e) => setRoleId(e.target.value)}>
            <option value="-1">Tous (9)</option>
            {overview.roles.map((r) => <option key={r.cluster_id} value={r.cluster_id}>{r.short}</option>)}
          </select>
        </div>
        <div className="field">
          <label>Couleur</label>
          <select value={colorMode} onChange={(e) => setColorMode(e.target.value as "role" | "entropy")}>
            <option value="role">Par Poste</option>
            <option value="entropy">Par Hybridité</option>
          </select>
        </div>
        <div className="field" style={{ flex: 1, minWidth: 190 }}>
          <label>Rechercher un joueur</label>
          <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Mbappé, Yamal, Rodri, Hakimi…" />
        </div>
        {search.trim().length >= 2 && listData && listData.players.length > 1 && (
          <div className="field" style={{ minWidth: 200 }}>
            <label>Sélection ({listData.players.length})</label>
            <select
              value={activeIdx ?? ""}
              onChange={(e) => setSelectedIdx(Number(e.target.value))}
            >
              {listData.players.slice(0, 20).map((p) => (
                <option key={p.idx} value={p.idx}>
                  {p.player} — {p.squad} ({p.season_label})
                </option>
              ))}
            </select>
          </div>
        )}
        <label style={{ display: "inline-flex", alignItems: "center", gap: 6, height: 35, padding: "0 8px", fontSize: 12.5, cursor: "pointer" }}>
          <input type="checkbox" checked={onlyHybrids} onChange={(e) => setOnlyHybrids(e.target.checked)} />
          Hybrides
        </label>
      </div>

      <div className="grid-main-side">
        <div className="card">
          <div className="card-head">
            <div className="card-title">Projection PCA 3D</div>
            <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
              {listData ? `${listData.returned.toLocaleString("fr-FR")} joueurs` : "…"}
            </span>
          </div>
          <PlotlyChart
            height={500}
            data={traces}
            layout={{
              margin: { t: 8, b: 8, l: 8, r: 8 },
              legend: { orientation: "h", y: -0.02, font: { size: 10.5 } },
              scene: {
                bgcolor: "rgba(0,0,0,0)",
                xaxis: { title: "PC1 (Offensif)", gridcolor: palette.grid },
                yaxis: { title: "PC2 (Construction)", gridcolor: palette.grid },
                zaxis: { title: "PC3 (Direct/Aérien)", gridcolor: palette.grid },
              },
            }}
            onPointClick={(cd) => setSelectedIdx(Number(cd))}
          />
        </div>

        <div className="card">
          <div className="card-head">
            <div className="card-title">Fiche Joueur</div>
            {detail && (
              <span className={`badge ${detail.is_hybrid ? "badge-amber" : "badge-emerald"}`}>
                {detail.is_hybrid ? "Hybride" : "Pur"}
              </span>
            )}
          </div>

          {detail && (
            <>
              <div
                style={{
                  padding: "12px 14px",
                  borderRadius: 9,
                  background: "var(--bg-subtle)",
                  borderLeft: `4px solid ${detail.role_color}`,
                  marginBottom: 14,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
                  <div>
                    <div style={{ fontFamily: "var(--font-serif)", fontSize: 18, fontWeight: 700 }}>{detail.player}</div>
                    <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                      {detail.squad} • {detail.season_label}
                    </div>
                  </div>
                  {detail.market_value_m !== null && (
                    <div className="mono" style={{ fontWeight: 700, fontSize: 15, color: "var(--emerald)" }}>
                      {detail.market_value_m} M€
                    </div>
                  )}
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 8 }}>
                  <span className="badge badge-neutral">{detail.age ?? "—"} ans</span>
                  <span className="badge badge-neutral">{detail.min} min</span>
                  <span className="badge badge-neutral">{detail.gls}B / {detail.ast}P</span>
                  {detail.foot !== "unknown" && <span className="badge badge-neutral">{detail.foot}</span>}
                </div>
              </div>

              {detail.stats && detail.stats.length > 0 && (
                <div style={{ marginBottom: 14 }}>
                  <div style={{ fontSize: 11, fontWeight: 700, textTransform: "uppercase", color: "var(--ink-muted)", marginBottom: 6 }}>
                    Statistiques Clés (Per 90)
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 6 }}>
                    {detail.stats.map((st) => (
                      <div
                        key={st.key}
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          padding: "5px 8px",
                          borderRadius: 6,
                          background: "var(--bg-subtle)",
                          fontSize: 11.8,
                        }}
                      >
                        <span style={{ color: "var(--ink-secondary)" }}>{st.label}</span>
                        <strong className="mono" style={{ color: "var(--ink-primary)" }}>
                          {st.value !== null ? st.value : "—"}
                        </strong>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div style={{ fontSize: 11, fontWeight: 700, textTransform: "uppercase", color: "var(--ink-muted)", marginBottom: 6 }}>
                Probabilités de Poste (GMM)
              </div>
              <div className="prob-stack" style={{ marginBottom: 14 }}>
                {detail.probabilities.slice(0, 5).map((p) => (
                  <div key={p.cluster_id} className="prob-row">
                    <span className="prob-label">{p.role_short}</span>
                    <div className="prob-track">
                      <div className="prob-fill" style={{ width: `${p.prob_pct}%`, background: p.color }} />
                    </div>
                    <span className="prob-pct">{p.prob_pct}%</span>
                  </div>
                ))}
              </div>

              <div style={{ fontSize: 11, fontWeight: 700, textTransform: "uppercase", color: "var(--ink-muted)", marginBottom: 6 }}>
                Profils Similaires
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                {detail.similar_players.map((s) => (
                  <button
                    key={s.player_idx}
                    type="button"
                    className="role-chip"
                    style={{ justifyContent: "space-between", width: "100%" }}
                    onClick={() => setSelectedIdx(s.player_idx)}
                  >
                    <span>
                      {s.player} <span style={{ fontWeight: 400, color: "var(--ink-muted)" }}>({s.squad} {s.season_label})</span>
                    </span>
                    <span className="mono" style={{ color: "var(--emerald)" }}>{s.similarity_pct}%</span>
                  </button>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </>
  );
}
