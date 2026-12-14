import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/api/client";
import { PlotlyChart } from "@/components/PlotlyChart";
import { useTheme } from "@/context/ThemeContext";
import type { TeamRecord } from "@/types/api";

export function TeamsPage() {
  const { palette } = useTheme();
  const { data: overview } = useQuery({ queryKey: ["overview"], queryFn: api.overview, staleTime: Infinity });
  const { data: metrics } = useQuery({ queryKey: ["metrics"], queryFn: api.metrics, staleTime: Infinity });

  const [comp, setComp] = useState("ALL");
  const [season, setSeason] = useState("2526");
  const [styleId, setStyleId] = useState("-1");
  const [club1, setClub1] = useState("Manchester City");
  const [club2, setClub2] = useState("Paris S-G");
  const [club3, setClub3] = useState("Arsenal");

  const { data: teamsData } = useQuery({
    queryKey: ["teams", comp, season, styleId],
    queryFn: () => api.teams({ comp, season, style_id: styleId }),
  });

  const clubsUnique = useMemo(() => [...new Set([club1, club2, club3].filter(Boolean))], [club1, club2, club3]);

  const { data: trajectories } = useQuery({
    queryKey: ["trajectories", clubsUnique],
    queryFn: () => Promise.all(clubsUnique.map((c) => api.teamTrajectory(c))),
    enabled: clubsUnique.length > 0,
  });

  const cubeTraces = useMemo(() => {
    const teams = teamsData?.teams ?? [];
    if (!overview || !teams.length) return [];
    const byStyle = new Map<number, TeamRecord[]>();
    teams.forEach((t) => {
      const arr = byStyle.get(t.style_id) ?? [];
      arr.push(t);
      byStyle.set(t.style_id, arr);
    });
    return overview.styles
      .map((st) => {
        const grp = byStyle.get(st.style_id) ?? [];
        if (!grp.length) return null;
        return {
          type: "scatter3d",
          mode: "markers",
          name: st.short,
          x: grp.map((t) => t.possession),
          y: grp.map((t) => t.pressing_haut),
          z: grp.map((t) => t.verticalite),
          text: grp.map(
            (t) =>
              `<b>${t.squad}</b> (${t.season_label})<br>${t.style_name}<br>Poss: ${t.possession} | Press: ${t.pressing_haut} | Vert: ${t.verticalite}`
          ),
          hoverinfo: "text",
          marker: { size: 6.2, color: st.color, opacity: 0.88 },
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
  }, [teamsData, overview]);

  const trajTraces = useMemo(() => {
    if (!trajectories) return [];
    const cols = [palette.blue, palette.emerald, palette.amber];
    const out: Record<string, unknown>[] = [];
    trajectories.forEach((tr, i) => {
      const c = cols[i % cols.length];
      out.push({
        type: "scatter",
        mode: "lines+markers",
        name: `${tr.squad} (Possession)`,
        x: tr.seasons.map((s) => s.season_label),
        y: tr.seasons.map((s) => s.possession),
        line: { color: c, width: 2.4 },
        marker: { size: 6.5 },
      });
      out.push({
        type: "scatter",
        mode: "lines+markers",
        name: `${tr.squad} (Pressing)`,
        x: tr.seasons.map((s) => s.season_label),
        y: tr.seasons.map((s) => s.pressing_haut),
        line: { color: c, width: 1.6, dash: "dot" },
        marker: { size: 5, symbol: "diamond" },
      });
    });
    return out;
  }, [trajectories, palette]);

  if (!overview) return <div className="card">Chargement…</div>;

  const algoBench = metrics?.team_styles?.algorithm_benchmark ?? [];

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Axe 2 — Styles de Jeu d'Équipes</h1>
          <p>Segmentation K-Means (5 styles) sur les 876 équipes-saisons (2017–2026) et comparaison de 5 algorithmes.</p>
        </div>
      </div>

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
          <label>Style de jeu</label>
          <select value={styleId} onChange={(e) => setStyleId(e.target.value)}>
            <option value="-1">Tous (5)</option>
            {overview.styles.map((s) => <option key={s.style_id} value={s.style_id}>{s.short}</option>)}
          </select>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-head">
            <div className="card-title">Cube Tactique 3D</div>
            <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>{teamsData?.total ?? 0} équipes</span>
          </div>
          <PlotlyChart
            height={470}
            data={cubeTraces}
            layout={{
              margin: { t: 8, b: 8, l: 8, r: 8 },
              legend: { orientation: "h", y: -0.02, font: { size: 10.5 } },
              scene: {
                bgcolor: "rgba(0,0,0,0)",
                xaxis: { title: "Possession (Z)", gridcolor: palette.grid },
                yaxis: { title: "Pressing Haut (Z)", gridcolor: palette.grid },
                zaxis: { title: "Verticalité (Z)", gridcolor: palette.grid },
              },
            }}
          />
        </div>

        <div className="card">
          <div className="card-head">
            <div className="card-title">Trajectoires 2017–2026</div>
          </div>
          <div className="grid-3" style={{ gap: 8, marginBottom: 10 }}>
            {[
              { val: club1, set: setClub1 },
              { val: club2, set: setClub2 },
              { val: club3, set: setClub3 },
            ].map((item, idx) => (
              <select
                key={idx}
                value={item.val}
                onChange={(e) => item.set(e.target.value)}
                style={{
                  height: 34,
                  padding: "0 8px",
                  borderRadius: 6,
                  border: "1px solid var(--border-strong)",
                  background: "var(--bg-input)",
                  color: "var(--ink-primary)",
                  fontSize: 12.5,
                }}
              >
                {overview.squads.map((sq) => (
                  <option key={sq} value={sq}>{sq}</option>
                ))}
              </select>
            ))}
          </div>
          <PlotlyChart
            height={425}
            data={trajTraces}
            layout={{
              margin: { t: 16, b: 64, l: 46, r: 16 },
              yaxis: { title: "Indice (Z-score)", gridcolor: palette.grid },
              legend: { orientation: "h", y: -0.22, font: { size: 10.5 } },
            }}
          />
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <div className="card-title">Comparaison des 5 Algorithmes (K = 5)</div>
          <span className="badge badge-emerald">Meilleur : K-Means (99,3 / 100)</span>
        </div>
        <div className="table-wrap">
          <table className="sci-table">
            <thead>
              <tr>
                <th>Algorithme</th>
                <th style={{ textAlign: "right" }}>Silhouette (↑)</th>
                <th style={{ textAlign: "right" }}>Davies-Bouldin (↓)</th>
                <th style={{ textAlign: "right" }}>Stabilité ARI (↑)</th>
                <th style={{ textAlign: "right" }}>Score (/100)</th>
              </tr>
            </thead>
            <tbody>
              {algoBench.map((r, i) => (
                <tr key={r.algorithm} className={i === 0 ? "row-best" : ""}>
                  <td><strong>{r.algorithm}</strong></td>
                  <td className="mono" style={{ textAlign: "right" }}>{r.silhouette.toFixed(4)}</td>
                  <td className="mono" style={{ textAlign: "right" }}>{r.davies_bouldin.toFixed(4)}</td>
                  <td className="mono" style={{ textAlign: "right", fontWeight: 700 }}>{r.stability_ari.toFixed(4)}</td>
                  <td className="mono" style={{ textAlign: "right", fontWeight: 700 }}>{r.composite_score.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
