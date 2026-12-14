import { useQuery } from "@tanstack/react-query";
import { api } from "@/api/client";
import { PlotlyChart } from "@/components/PlotlyChart";
import { useTheme } from "@/context/ThemeContext";

export function MethodologyPage() {
  const { palette } = useTheme();
  const { data, isLoading } = useQuery({
    queryKey: ["methodology"],
    queryFn: api.methodology,
    staleTime: Infinity,
  });

  if (isLoading || !data) {
    return <div className="card">Chargement…</div>;
  }

  const a = data.audit;

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Données & Préparation</h1>
          <p>
            Corpus FBref / StatsBomb (2017–2026) enrichi par Transfermarkt, nettoyé et normalisé en 36 variables tactiques Per 90.
          </p>
        </div>
      </div>

      <div className="grid-4">
        <div className="kpi-tile">
          <div className="kpi-label">Observations Brutes</div>
          <div className="kpi-value">{a.n_rows_raw.toLocaleString("fr-FR")}</div>
          <div className="kpi-sub">{a.n_cols_raw} colonnes • {a.duplicates_raw} doublon</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Base Retenue (9 saisons)</div>
          <div className="kpi-value">{data.n_players_total.toLocaleString("fr-FR")}</div>
          <div className="kpi-sub">≥ 900 min • {a.goalkeepers_excluded} gardiens exclus</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Variables Sélectionnées</div>
          <div className="kpi-value">{a.n_tactical_features}</div>
          <div className="kpi-sub">5 piliers • 0 paire colinéaire ≥ 0,95</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Winsorisation</div>
          <div className="kpi-value">0,5 % – 99,5 %</div>
          <div className="kpi-sub">{a.outliers_winsorized_cells.toLocaleString("fr-FR")} cellules bornées + Z-score</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-head">
            <div className="card-title">Joueurs-Saisons par Saison</div>
            <span className="card-caption">Bleu : entraînement • Ambre : 2025-26 hors-échantillon</span>
          </div>
          <PlotlyChart
            height={300}
            data={[
              {
                type: "bar",
                x: data.seasons.map((s) => s.season_label),
                y: data.seasons.map((s) => s.n_players),
                text: data.seasons.map((s) => s.n_players.toLocaleString("fr-FR")),
                textposition: "outside",
                marker: {
                  color: data.seasons.map((s) => (s.is_out_of_time ? palette.amber : palette.blue)),
                },
              },
            ]}
            layout={{
              margin: { t: 20, r: 14, b: 40, l: 46 },
              yaxis: { range: [0, 1750], gridcolor: palette.grid },
            }}
          />
        </div>

        <div className="card">
          <div className="card-head">
            <div className="card-title">Répartition par Championnat</div>
          </div>
          <PlotlyChart
            height={300}
            data={[
              {
                type: "bar",
                orientation: "h",
                y: data.leagues.map((l) => l.comp),
                x: data.leagues.map((l) => l.n_players),
                text: data.leagues.map((l) => l.n_players.toLocaleString("fr-FR")),
                textposition: "outside",
                marker: { color: palette.emerald },
              },
            ]}
            layout={{
              margin: { t: 16, r: 44, b: 36, l: 150 },
              xaxis: { range: [0, 3200], gridcolor: palette.grid },
            }}
          />
        </div>
      </div>

      {/* Tableau concis des choix de préparation */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-head">
          <div className="card-title">Points Clés du Prétraitement</div>
        </div>
        <div className="table-wrap">
          <table className="sci-table">
            <thead>
              <tr>
                <th>Étape</th>
                <th>Traitement appliqué</th>
                <th>Impact mesuré</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Normalisation Per 90</strong></td>
                <td>Conversion des tacles par tiers en Per 90 ; exclusion des taux (%) de la division</td>
                <td>Suppression du biais COVID Ligue 1 2019-20 (<span className="mono">-0,702 → {a.team_indices_check?.ligue1_1920_pressing_mean ?? -0.092}</span>)</td>
              </tr>
              <tr>
                <td><strong>Filtrage & Redondances</strong></td>
                <td>Temps de jeu ≥ 900 min (≥ 600 en 25-26), retrait des gardiens et des variables colinéaires</td>
                <td>Corrélation max réduite à <span className="mono">|r| = {a.max_pairwise_abs_corr}</span> (36 variables utiles)</td>
              </tr>
              <tr>
                <td><strong>Pipeline scikit-learn</strong></td>
                <td>Imputation médiane (&lt; 0,9 % NaN) → Winsorisation [0,5 % ; 99,5 %] → Standardisation Z-score</td>
                <td>Zéro fuite de données ; même pipeline figé appliqué à la saison 2025-26</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* 5 piliers propres sans noms de colonnes bruts */}
      <div className="card">
        <div className="card-head">
          <div className="card-title">Les 5 Piliers Tactiques (36 Variables)</div>
        </div>
        <div className="grid-3" style={{ marginBottom: 0 }}>
          {data.pillars.map((pillar) => (
            <div
              key={pillar.name}
              style={{
                padding: 14,
                borderRadius: 9,
                background: "var(--bg-subtle)",
                border: "1px solid var(--border)",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <strong style={{ fontSize: 13 }}>{pillar.name}</strong>
                <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>{pillar.features.length}</span>
              </div>
              <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12.2, color: "var(--ink-secondary)", lineHeight: 1.6 }}>
                {pillar.features.map((f) => (
                  <li key={f.key}>{f.label}</li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}
