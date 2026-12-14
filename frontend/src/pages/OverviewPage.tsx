import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/api/client";
import { Pitch3D } from "@/components/Pitch3D";

export function OverviewPage() {
  const navigate = useNavigate();
  const { data: overview, isLoading } = useQuery({
    queryKey: ["overview"],
    queryFn: api.overview,
    staleTime: Infinity,
  });

  const [selectedRoleId, setSelectedRoleId] = useState<number>(3);

  if (isLoading || !overview) {
    return <div className="card">Chargement…</div>;
  }

  const k = overview.kpis;
  const activeRole =
    overview.roles.find((r) => r.cluster_id === selectedRoleId) ?? overview.roles[0];

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Analyse Tactique du Football par Machine Learning</h1>
          <p>
            Profilage des joueurs, classification des styles collectifs et recommandation de recrues sur le Top 5 européen (2017–2026).
          </p>
        </div>
      </div>

      {/* 4 indicateurs essentiels */}
      <div className="grid-4">
        <div className="kpi-tile">
          <div className="kpi-label">Joueurs-Saisons</div>
          <div className="kpi-value">{k.n_players.toLocaleString("fr-FR")}</div>
          <div className="kpi-sub">{k.n_seasons} saisons · {k.n_hybrids.toLocaleString("fr-FR")} profils hybrides</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Équipes-Saisons</div>
          <div className="kpi-value">{k.n_teams.toLocaleString("fr-FR")}</div>
          <div className="kpi-sub">{k.n_team_styles} styles de jeu (K-Means)</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Précision 5-fold CV</div>
          <div className="kpi-value">{k.cv_accuracy_pct} %</div>
          <div className="kpi-sub">{k.cv_pure_accuracy_pct} % sur profils purs</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Couverture Transfermarkt</div>
          <div className="kpi-value">{k.tm_match_rate_pct} %</div>
          <div className="kpi-sub">Valeurs marchandes & profils physiques</div>
        </div>
      </div>

      {/* Modèle Spatial 3D + Inspecteur des 9 postes */}
      <div className="grid-main-side">
        <div className="card">
          <div className="card-head">
            <div className="card-title">Répartition Spatiale des 9 Postes (GMM)</div>
          </div>
          <Pitch3D
            roles={overview.roles}
            selectedRoleId={activeRole.cluster_id}
            onSelectRole={setSelectedRoleId}
          />
        </div>

        <div className="card">
          <div className="card-head">
            <div className="card-title">Détail du Poste</div>
            <span className="badge badge-neutral mono">{activeRole.share_pct} % de l'effectif</span>
          </div>

          <div
            style={{
              padding: "14px 16px",
              borderRadius: 9,
              background: "var(--bg-subtle)",
              borderLeft: `4px solid ${activeRole.color}`,
            }}
          >
            <div style={{ fontFamily: "var(--font-serif)", fontSize: 17, fontWeight: 700, marginBottom: 6 }}>
              {activeRole.name}
            </div>
            <p style={{ fontSize: 12.8, color: "var(--ink-secondary)", marginBottom: 12 }}>
              {activeRole.description}
            </p>
            <div style={{ display: "flex", gap: 18, fontSize: 12 }}>
              <span>Joueurs : <strong className="mono">{activeRole.count.toLocaleString("fr-FR")}</strong></span>
              <span>Pureté : <strong className="mono">{activeRole.mean_purity_pct}%</strong></span>
              <span>Hybrides : <strong className="mono">{activeRole.hybrid_pct}%</strong></span>
            </div>
          </div>

          <div className="role-grid">
            {overview.roles.map((r) => (
              <button
                key={r.cluster_id}
                type="button"
                className={`role-chip ${r.cluster_id === activeRole.cluster_id ? "active" : ""}`}
                onClick={() => setSelectedRoleId(r.cluster_id)}
              >
                <span style={{ width: 8, height: 8, borderRadius: "50%", background: r.color, flexShrink: 0 }} />
                <span>{r.short}</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Accès rapide aux 3 axes */}
      <div className="grid-3" style={{ marginBottom: 0 }}>
        <div
          className="card"
          style={{ cursor: "pointer", borderTop: "3px solid var(--academic-blue)" }}
          onClick={() => navigate("/axe-1-joueurs")}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
            <span className="badge badge-blue">Axe 1</span>
            <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>91,5 % CV →</span>
          </div>
          <h3 style={{ fontSize: 16, marginBottom: 4 }}>Profilage des Joueurs</h3>
          <p style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
            Simulateur temps réel (GMM + HistGB), Galaxie PCA 3D et comparateur Radar.
          </p>
        </div>

        <div
          className="card"
          style={{ cursor: "pointer", borderTop: "3px solid var(--emerald)" }}
          onClick={() => navigate("/axe-2-equipes")}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
            <span className="badge badge-emerald">Axe 2</span>
            <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>ARI 0,912 →</span>
          </div>
          <h3 style={{ fontSize: 16, marginBottom: 4 }}>Styles d'Équipes</h3>
          <p style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
            Cube Tactique 3D (Possession × Pressing × Verticalité) et trajectoires 2017–2026.
          </p>
        </div>

        <div
          className="card"
          style={{ cursor: "pointer", borderTop: "3px solid var(--amber)" }}
          onClick={() => navigate("/axe-3-recrutement")}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
            <span className="badge badge-amber">Axe 3</span>
            <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>AUC 0,820 →</span>
          </div>
          <h3 style={{ fontSize: 16, marginBottom: 4 }}>Recrutement & Tactical Fit</h3>
          <p style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
            Recommandation par style de jeu, explicabilité SHAP et filtre budget Moneyball.
          </p>
        </div>
      </div>
    </>
  );
}
