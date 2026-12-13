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
    return <div className="card">Chargement de l'audit des données…</div>;
  }

  const a = data.audit;
  const tm = data.transfermarkt;

  return (
    <>
      <div className="page-head">
        <div>
          <div className="page-eyebrow">Section 1 • Protocole Expérimental & Data Engineering</div>
          <h1>Données, Nettoyage et Sélection des 36 Variables Tactiques</h1>
          <p>
            Traçabilité complète du corpus brut (FBref/StatsBomb + Opta 2025-26 + Transfermarkt)
            jusqu'aux matrices standardisées utilisées par les algorithmes.
          </p>
        </div>
        <span className="badge badge-emerald mono">random_state = 42 • Zéro leakage</span>
      </div>

      <div className="kpi-grid">
        <div className="kpi-tile">
          <div className="kpi-label">Dataset Brut Historique</div>
          <div className="kpi-value">{a.n_rows_raw.toLocaleString("fr-FR")}</div>
          <div className="kpi-sub">{a.n_cols_raw} colonnes • {a.duplicates_raw} doublon</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Gardiens Exclus (GK)</div>
          <div className="kpi-value">{a.goalkeepers_excluded.toLocaleString("fr-FR")}</div>
          <div className="kpi-sub">Filtre ≥ 900 min (≥ 600 en 25-26)</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Base Finale (9 saisons)</div>
          <div className="kpi-value">{data.n_players_total.toLocaleString("fr-FR")}</div>
          <div className="kpi-sub">{data.n_teams_total} équipes-saisons</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Cellules Winsorisées</div>
          <div className="kpi-value">{a.outliers_winsorized_cells.toLocaleString("fr-FR")}</div>
          <div className="kpi-sub">Quantiles 0,5 % – 99,5 %</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Corrélation Max |r|</div>
          <div className="kpi-value">{a.max_pairwise_abs_corr}</div>
          <div className="kpi-sub">0 paire colinéaire ≥ 0,95</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-head">
            <div>
              <div className="card-title">Volumétrie par Saison (Train vs Hors-Échantillon)</div>
              <div className="card-caption">2017–2025 en entraînement figé • 2025-26 (Opta v25, 21 J.) en inférence out-of-time</div>
            </div>
          </div>
          <PlotlyChart
            height={320}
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
              margin: { t: 24, r: 16, b: 44, l: 48 },
              yaxis: { title: "Joueurs-saisons retenus", range: [0, 1750], gridcolor: palette.grid },
            }}
          />
        </div>

        <div className="card">
          <div className="card-head">
            <div>
              <div className="card-title">Répartition par Championnat (Top 5 Européen)</div>
              <div className="card-caption">Équilibre représentatif sur 9 saisons complètes</div>
            </div>
          </div>
          <PlotlyChart
            height={320}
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
              margin: { t: 18, r: 44, b: 38, l: 155 },
              xaxis: { title: "Joueurs-saisons", range: [0, 3200], gridcolor: palette.grid },
            }}
          />
        </div>
      </div>

      {/* Audit des 4 corrections critiques */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-head">
          <div className="card-title">Audit Qualité — 4 Anomalies Critiques Corrigées Avant Modélisation</div>
          {tm && (
            <span className="badge badge-emerald mono">
              Transfermarkt : {tm.matching_quality.match_rate_pct} % matchés
            </span>
          )}
        </div>
        <div className="grid-2" style={{ marginBottom: 0 }}>
          <div className="callout">
            <strong>1. Correction des tacles par tiers (Biais COVID Ligue 1 2019-20) :</strong> les colonnes{" "}
            <code className="mono">Tkl_Def/Mid/Att 3rd</code> étaient restées en totaux bruts. Leur conversion en{" "}
            <em>Per 90</em> a corrigé l'indice de pressing moyen de Ligue 1 19-20 de{" "}
            <strong className="mono">-0,702 → {a.team_indices_check?.ligue1_1920_pressing_mean ?? -0.092}</strong>.
          </div>
          <div className="callout">
            <strong>2. Suppression des doubles divisions & fuites de cible :</strong> élimination des taux (%) divisés par
            90 min, des indicateurs de succès collectif (<code className="mono">+/-</code>) et des 23 paires colinéaires{" "}
            <code className="mono">|r| ≥ 0,99</code> pour éviter la dilution du Score de Silhouette.
          </div>
          <div className="callout">
            <strong>3. Prétraitement ajusté strictement dans chaque fold :</strong> imputation médiane (&lt; 0,9 % de
            valeurs manquantes), winsorisation <code className="mono">0,5 % – 99,5 %</code> et standardisation{" "}
            <strong>Z-score</strong> encapsulées dans un <code className="mono">Pipeline</code> scikit-learn sérialisé.
          </div>
          <div className="callout">
            <strong>4. Inférence hors-échantillon 2025-26 + Transfermarkt :</strong> la saison en cours (Opta v25, 267
            colonnes) est projetée dans le pipeline figé 2017–2025 (zéro dérive de clusters), enrichie par{" "}
            <strong className="mono">{tm ? tm.transfermarkt_sources.valuations_total.toLocaleString("fr-FR") : "656 301"}</strong>{" "}
            valorisations historiques Transfermarkt.
          </div>
        </div>
      </div>

      {/* Les 5 piliers des 36 variables */}
      <div className="card">
        <div className="card-head">
          <div className="card-title">Taxonomie des 36 Variables Tactiques Retenues (5 Piliers Équilibrés)</div>
          <span className="badge badge-blue mono">{a.n_tactical_features} variables Per-90</span>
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
                <span className="badge badge-neutral mono">{pillar.features.length}</span>
              </div>
              <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.65 }}>
                {pillar.features.map((f) => (
                  <li key={f.key}>
                    {f.label} <span className="mono" style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>({f.key})</span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}
