import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/api/client";
import { PlotlyChart } from "@/components/PlotlyChart";
import { useTheme } from "@/context/ThemeContext";
import type { OverviewResponse, PlayerRecord, PredictRoleResponse } from "@/types/api";

type SubTab = "simulator" | "galaxy" | "compare";

export function PlayersPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialTab = (searchParams.get("tab") as SubTab) || "simulator";
  const [tab, setTab] = useState<SubTab>(initialTab);
  const urlPlayerIdx = searchParams.get("player") ? Number(searchParams.get("player")) : null;

  const { data: overview } = useQuery({
    queryKey: ["overview"],
    queryFn: api.overview,
    staleTime: Infinity,
  });

  useEffect(() => {
    const t = searchParams.get("tab") as SubTab | null;
    if (t && (t === "simulator" || t === "galaxy" || t === "compare")) {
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
          <div className="page-eyebrow">Axe 1 • Micro-Analyse Individuelle (PCA 7D + GMM K=9 + HistGB)</div>
          <h1>Profilage Tactique des Joueurs & Détection d'Hybridité</h1>
          <p>
            Teste l'inférence multi-algorithmes en temps réel, explore les 13 114 joueurs dans la Galaxie PCA 3D
            ou compare deux joueurs réels sur 8 dimensions normalisées.
          </p>
        </div>
      </div>

      <div className="tab-bar" role="tablist">
        <button type="button" className={`tab-btn ${tab === "simulator" ? "active" : ""}`} onClick={() => changeTab("simulator")}>
          1. Simulateur Multi-ML (Live)
        </button>
        <button type="button" className={`tab-btn ${tab === "galaxy" ? "active" : ""}`} onClick={() => changeTab("galaxy")}>
          2. Galaxie PCA 3D & Dossier Joueur
        </button>
        <button type="button" className={`tab-btn ${tab === "compare" ? "active" : ""}`} onClick={() => changeTab("compare")}>
          3. Comparateur Radar Face-à-Face
        </button>
      </div>

      {tab === "simulator" && <SimulatorSubView overview={overview} />}
      {tab === "galaxy" && <GalaxySubView overview={overview} initialPlayerIdx={urlPlayerIdx} />}
      {tab === "compare" && <CompareSubView />}
    </>
  );
}

/* ── 1. SIMULATEUR MULTI-ML ──────────────────────────────────────────────── */
function SimulatorSubView({ overview }: { overview: OverviewResponse }) {
  const { palette } = useTheme();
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

  return (
    <>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 14 }}>
        {Object.entries(overview.simulator_presets).map(([name, vals]) => (
          <button
            key={name}
            type="button"
            className="btn btn-ghost"
            onClick={() => setFeatures((prev) => ({ ...prev, ...vals }))}
          >
            {name}
          </button>
        ))}
        <button
          type="button"
          className="btn btn-ghost"
          onClick={() => {
            const meds: Record<string, number> = {};
            overview.simulator_sliders.forEach((s) => (meds[s.key] = s.median));
            setFeatures(meds);
          }}
        >
          Réinitialiser (Médianes)
        </button>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-head">
            <div className="card-title">Variables d'Entrée (Statistiques Per 90)</div>
            <span className="badge badge-neutral mono">12 / 36 curseurs actifs</span>
          </div>
          <div className="sliders-grid">
            {overview.simulator_sliders.map((s) => (
              <div key={s.key} className="slider-box">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 4 }}>
                  <div>
                    <div style={{ fontSize: 12, fontWeight: 600 }}>{s.label}</div>
                    <div style={{ fontSize: 10, color: "var(--ink-muted)", textTransform: "uppercase" }}>{s.group}</div>
                  </div>
                  <span className="mono" style={{ fontWeight: 700, color: "var(--academic-blue)" }}>
                    {(features[s.key] ?? s.median).toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={s.min}
                  max={s.max}
                  step={s.step}
                  value={features[s.key] ?? s.median}
                  onChange={(e) => setFeatures((prev) => ({ ...prev, [s.key]: parseFloat(e.target.value) }))}
                />
              </div>
            ))}
          </div>
        </div>

        <div className="card">
          <div className="card-head">
            <div className="card-title">Inférence Multi-Algorithmes (Calibrée)</div>
            {pred && (
              <span className={`badge ${pred.is_hybrid ? "badge-amber" : "badge-emerald"} mono`}>
                {pred.is_hybrid ? `Hybride • H=${pred.entropy}` : `Pur • H=${pred.entropy}`}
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
                  padding: "12px 14px",
                  borderRadius: 9,
                  background: "var(--bg-subtle)",
                  borderLeft: `4px solid ${pred.role_color}`,
                  marginBottom: 12,
                }}
              >
                <div>
                  <div style={{ fontSize: 11, fontWeight: 600, color: "var(--ink-muted)", textTransform: "uppercase" }}>
                    {pred.macro_position} • PCA ({pred.pc1}, {pred.pc2}, {pred.pc3})
                  </div>
                  <div style={{ fontFamily: "var(--font-serif)", fontSize: 18, fontWeight: 700 }}>
                    {pred.role_name}
                  </div>
                  <div style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                    2e rôle : <strong>{pred.role_secondaire_short}</strong> ({pred.prob_secondaire}%)
                  </div>
                </div>
                <div className="mono" style={{ fontSize: 26, fontWeight: 700, color: pred.role_color }}>
                  {pred.prob_principal}%
                </div>
              </div>

              <div className="grid-3" style={{ gap: 8, marginBottom: 14 }}>
                {pred.model_votes.map((v) => (
                  <div
                    key={v.model}
                    style={{
                      padding: "9px 10px",
                      borderRadius: 8,
                      background: "var(--bg-subtle)",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <div style={{ fontSize: 10.5, fontWeight: 600, color: "var(--ink-muted)" }}>{v.model}</div>
                    <div style={{ fontSize: 13, fontWeight: 700, margin: "3px 0" }}>{v.role_short}</div>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                      <strong className="mono" style={{ color: "var(--academic-blue)" }}>{v.confidence_pct}%</strong>
                      <span style={{ color: "var(--ink-muted)" }}>{v.cv_metric}</span>
                    </div>
                  </div>
                ))}
              </div>

              <div className="prob-stack" style={{ marginBottom: 12 }}>
                {pred.probabilities.slice(0, 6).map((p) => (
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
                height={235}
                data={[
                  {
                    type: "scatterpolar",
                    r: [...pred.radar.z_values, pred.radar.z_values[0]],
                    theta: [...pred.radar.labels, pred.radar.labels[0]],
                    fill: "toself",
                    fillcolor: "rgba(30,58,138,0.16)",
                    line: { color: pred.role_color, width: 2.2 },
                  },
                ]}
                layout={{
                  margin: { t: 22, b: 22, l: 38, r: 38 },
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
                  5 Sosies Statistiques les Plus Proches (PCA 7D)
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                  {pred.similar_players.map((s) => (
                    <span key={s.player_idx} className="badge badge-neutral">
                      {s.player} ({s.squad} {s.season_label}){" "}
                      <strong className="mono" style={{ color: "var(--emerald)" }}>{s.similarity_pct}%</strong>
                    </span>
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </>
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
            (p) =>
              `<b>${p.player}</b> (${p.squad} ${p.season_label})<br>${p.role_short} (${p.prob_principal}%) | H=${p.entropy}`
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
            <option value="ALL">Tous championnats</option>
            {overview.comps.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <div className="field">
          <label>Saison</label>
          <select value={season} onChange={(e) => setSeason(e.target.value)}>
            <option value="0">Toutes saisons (9)</option>
            {overview.seasons.map((s) => <option key={s.Season} value={s.Season}>{s.Season_Label}</option>)}
          </select>
        </div>
        <div className="field">
          <label>Rôle GMM</label>
          <select value={roleId} onChange={(e) => setRoleId(e.target.value)}>
            <option value="-1">Tous les rôles (9)</option>
            {overview.roles.map((r) => <option key={r.cluster_id} value={r.cluster_id}>{r.short}</option>)}
          </select>
        </div>
        <div className="field">
          <label>Coloration 3D</label>
          <select value={colorMode} onChange={(e) => setColorMode(e.target.value as "role" | "entropy")}>
            <option value="role">Par Rôle GMM</option>
            <option value="entropy">Par Entropie (Hybridité)</option>
          </select>
        </div>
        <div className="field" style={{ flex: 1, minWidth: 180 }}>
          <label>Recherche</label>
          <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Mbappé, Yamal, Rodri…" />
        </div>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 7, height: 35, padding: "0 10px", fontSize: 12.5, cursor: "pointer" }}>
          <input type="checkbox" checked={onlyHybrids} onChange={(e) => setOnlyHybrids(e.target.checked)} />
          Hybrides seuls
        </label>
      </div>

      <div className="grid-main-side">
        <div className="card">
          <div className="card-head">
            <div className="card-title">Projection PCA 3D (61,73 % de variance)</div>
            <span className="badge badge-blue mono">
              {listData ? `${listData.returned.toLocaleString("fr-FR")} / ${listData.total_matched.toLocaleString("fr-FR")} joueurs` : "…"}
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
            <div className="card-title">Dossier Individuel</div>
            {detail && (
              <span className={`badge ${detail.is_hybrid ? "badge-amber" : "badge-emerald"} mono`}>
                {detail.is_hybrid ? `Hybride • H=${detail.entropy}` : `Pur • ${detail.prob_principal}%`}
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
                      {detail.squad} • {detail.comp} • {detail.season_label}
                    </div>
                  </div>
                  <div className="mono" style={{ fontWeight: 700, fontSize: 15, color: "var(--emerald)" }}>
                    {detail.market_value_m !== null ? `${detail.market_value_m} M€` : "N/A"}
                  </div>
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 8 }}>
                  <span className="badge badge-neutral">{detail.age ?? "—"} ans</span>
                  <span className="badge badge-neutral">{detail.min} min</span>
                  <span className="badge badge-neutral">{detail.gls}B / {detail.ast}P</span>
                  <span className="badge badge-neutral">Pied : {detail.foot}</span>
                  {detail.height_cm && <span className="badge badge-neutral">{detail.height_cm} cm</span>}
                </div>
              </div>

              <div style={{ fontSize: 11, fontWeight: 700, textTransform: "uppercase", color: "var(--ink-muted)", marginBottom: 6 }}>
                Probabilités GMM (Top 5)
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
                Sosies Statistiques (PCA 7D)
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

/* ── 3. COMPARATEUR RADAR ────────────────────────────────────────────────── */
function CompareSubView() {
  const { palette } = useTheme();
  const [qA, setQA] = useState("Kylian Mbappé");
  const [qB, setQB] = useState("Lamine Yamal");
  const [idxA, setIdxA] = useState<number | null>(null);
  const [idxB, setIdxB] = useState<number | null>(null);

  const { data: listA } = useQuery({
    queryKey: ["cmp-search", qA],
    queryFn: () => api.players({ search: qA, limit: 8 }),
    enabled: qA.trim().length >= 2,
  });
  const { data: listB } = useQuery({
    queryKey: ["cmp-search", qB],
    queryFn: () => api.players({ search: qB, limit: 8 }),
    enabled: qB.trim().length >= 2,
  });

  const resolvedA = idxA ?? listA?.players[0]?.idx ?? null;
  const resolvedB = idxB ?? listB?.players[0]?.idx ?? null;

  const { data: cmp } = useQuery({
    queryKey: ["compare", resolvedA, resolvedB],
    queryFn: () => api.compare(resolvedA!, resolvedB!),
    enabled: resolvedA !== null && resolvedB !== null,
  });

  const setPreset = (a: string, b: string) => {
    setIdxA(null);
    setIdxB(null);
    setQA(a);
    setQB(b);
  };

  return (
    <>
      <div className="toolbar">
        <div className="field" style={{ flex: 1, minWidth: 220 }}>
          <label>Joueur A (Bleu)</label>
          <input value={qA} onChange={(e) => { setQA(e.target.value); setIdxA(null); }} placeholder="Rechercher Joueur A…" />
          {listA && listA.players.length > 1 && (
            <select
              style={{ marginTop: 4 }}
              value={resolvedA ?? ""}
              onChange={(e) => setIdxA(Number(e.target.value))}
            >
              {listA.players.map((p) => (
                <option key={p.idx} value={p.idx}>
                  {p.player} — {p.squad} ({p.season_label})
                </option>
              ))}
            </select>
          )}
        </div>
        <div className="field" style={{ flex: 1, minWidth: 220 }}>
          <label>Joueur B (Ambre)</label>
          <input value={qB} onChange={(e) => { setQB(e.target.value); setIdxB(null); }} placeholder="Rechercher Joueur B…" />
          {listB && listB.players.length > 1 && (
            <select
              style={{ marginTop: 4 }}
              value={resolvedB ?? ""}
              onChange={(e) => setIdxB(Number(e.target.value))}
            >
              {listB.players.map((p) => (
                <option key={p.idx} value={p.idx}>
                  {p.player} — {p.squad} ({p.season_label})
                </option>
              ))}
            </select>
          )}
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <button type="button" className="btn btn-ghost" onClick={() => setPreset("Kylian Mbappé", "Lamine Yamal")}>Mbappé vs Yamal</button>
          <button type="button" className="btn btn-ghost" onClick={() => setPreset("Rodri", "Vitinha")}>Rodri vs Vitinha</button>
          <button type="button" className="btn btn-ghost" onClick={() => setPreset("Achraf Hakimi", "Trent Alexander-Arnold")}>Hakimi vs TAA</button>
        </div>
      </div>

      {cmp && (
        <div className="grid-2">
          <div className="card">
            <div className="card-head"><div className="card-title">Empreinte Tactique Comparée (8 Axes Z-Score)</div></div>
            <PlotlyChart
              height={370}
              data={[
                {
                  type: "scatterpolar",
                  name: `${cmp.player_a.player} (${cmp.player_a.season_label})`,
                  r: [...cmp.player_a.radar.z_values, cmp.player_a.radar.z_values[0]],
                  theta: [...cmp.player_a.radar.labels, cmp.player_a.radar.labels[0]],
                  fill: "toself",
                  fillcolor: "rgba(30,58,138,0.16)",
                  line: { color: "#1e3a8a", width: 2.3 },
                },
                {
                  type: "scatterpolar",
                  name: `${cmp.player_b.player} (${cmp.player_b.season_label})`,
                  r: [...cmp.player_b.radar.z_values, cmp.player_b.radar.z_values[0]],
                  theta: [...cmp.player_b.radar.labels, cmp.player_b.radar.labels[0]],
                  fill: "toself",
                  fillcolor: "rgba(180,83,9,0.16)",
                  line: { color: "#b45309", width: 2.3 },
                },
              ]}
              layout={{
                margin: { t: 28, b: 36, l: 48, r: 48 },
                legend: { orientation: "h", y: -0.14 },
                polar: {
                  bgcolor: "rgba(0,0,0,0)",
                  radialaxis: { visible: true, range: [-2.2, 3.2], gridcolor: palette.grid },
                  angularaxis: { gridcolor: palette.grid },
                },
              }}
            />
          </div>

          <div className="card">
            <div className="card-head"><div className="card-title">Tableau d'Écarts Statistiques (Per 90)</div></div>
            <div className="table-wrap">
              <table className="sci-table">
                <thead>
                  <tr>
                    <th>Variable</th>
                    <th style={{ textAlign: "right" }}>{cmp.player_a.player}</th>
                    <th style={{ textAlign: "right" }}>{cmp.player_b.player}</th>
                    <th style={{ textAlign: "right" }}>Écart ΔZ</th>
                  </tr>
                </thead>
                <tbody>
                  {cmp.deltas.map((d) => (
                    <tr key={d.label}>
                      <td>{d.label}</td>
                      <td className="mono" style={{ textAlign: "right" }}>{d.a_raw}</td>
                      <td className="mono" style={{ textAlign: "right" }}>{d.b_raw}</td>
                      <td
                        className="mono"
                        style={{
                          textAlign: "right",
                          fontWeight: 700,
                          color: d.diff_z >= 0 ? "var(--academic-blue)" : "var(--amber)",
                        }}
                      >
                        {d.diff_z > 0 ? "+" : ""}{d.diff_z}σ
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
