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
    return <div className="card">Chargement du pipeline analytique…</div>;
  }

  const k = overview.kpis;
  const activeRole =
    overview.roles.find((r) => r.cluster_id === selectedRoleId) ?? overview.roles[0];

  return (
    <>
      <div className="page-head">
        <div>
          <div className="page-eyebrow">Master SDSI (S1) • Faculté des Sciences et Techniques de Fès</div>
          <h1>Analyse Tactique du Football par Apprentissage Automatique</h1>
          <p>
            Étude multi-échelles sur le Top 5 européen (2017–2026) couplant réduction de dimension (PCA),
            clustering probabiliste (GMM), segmentation collective (K-Means), recrutement supervisé
            (Style-Affinity + SHAP) et valorisation Transfermarkt.
          </p>
        </div>
        <span className="badge badge-blue mono">v3.0 • React + FastAPI</span>
      </div>

      {/* Chaîne méthodologique visuelle */}
      <div className="pipeline-flow">
        <div className="pipe-step">
          <div className="pipe-num">ÉTAPE 01</div>
          <div className="pipe-title">Préparation & Audit</div>
          <div className="pipe-desc">36 variables Per-90 • Winsorisation 0,5–99,5% • Z-score</div>
        </div>
        <div className="pipe-step">
          <div className="pipe-num">ÉTAPE 02</div>
          <div className="pipe-title">Réduction PCA</div>
          <div className="pipe-desc">d* = 7 axes (77,42 % var.) • Kaiser = Horn = 7</div>
        </div>
        <div className="pipe-step" style={{ borderTopColor: "var(--academic-blue-mid)" }}>
          <div className="pipe-num">AXE 1 • MICRO</div>
          <div className="pipe-title">GMM (K=9) + HistGB</div>
          <div className="pipe-desc">91,48 % CV • 3 050 hybrides • Temp. Scaling -25% LogLoss</div>
        </div>
        <div className="pipe-step" style={{ borderTopColor: "var(--emerald)" }}>
          <div className="pipe-num">AXE 2 • MACRO</div>
          <div className="pipe-title">K-Means (K=5)</div>
          <div className="pipe-desc">Score 99,3/100 • ARI bootstrap 0,912 sur 5 algos</div>
        </div>
        <div className="pipe-step" style={{ borderTopColor: "var(--amber)" }}>
          <div className="pipe-num">AXE 3 • FIT</div>
          <div className="pipe-title">LogReg + SHAP + ROI</div>
          <div className="pipe-desc">AUC 0,820 • P@10 70% • Backtest 227 transferts</div>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="kpi-grid">
        <div className="kpi-tile">
          <div className="kpi-label">Joueurs-Saisons</div>
          <div className="kpi-value">{k.n_players.toLocaleString("fr-FR")}</div>
          <div className="kpi-sub">{k.n_seasons} saisons (2017–2026)</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Équipes-Saisons</div>
          <div className="kpi-value">{k.n_teams.toLocaleString("fr-FR")}</div>
          <div className="kpi-sub">{k.n_team_styles} philosophies K-Means</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Profils Hybrides</div>
          <div className="kpi-value">{k.n_hybrids.toLocaleString("fr-FR")}</div>
          <div className="kpi-sub">{k.hybrid_pct} % détectés par GMM</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Validation 5-fold CV</div>
          <div className="kpi-value">{k.cv_accuracy_pct} %</div>
          <div className="kpi-sub">{k.cv_pure_accuracy_pct} % sur joueurs purs</div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-label">Matching Transfermarkt</div>
          <div className="kpi-value">{k.tm_match_rate_pct} %</div>
          <div className="kpi-sub">{k.ecosystem_rows.toLocaleString("fr-FR")} lignes sources</div>
        </div>
      </div>

      {/* 3 Axes cliquables */}
      <div className="grid-3">
        <div
          className="card"
          style={{ cursor: "pointer", borderTop: "3px solid var(--academic-blue)" }}
          onClick={() => navigate("/axe-1-joueurs")}
        >
          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
            <span className="badge badge-blue">Axe 1 • Micro-analyse</span>
            <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>Explorer →</span>
          </div>
          <h3 style={{ fontSize: 16, marginBottom: 4 }}>Profilage des Joueurs (Stats → Rôle)</h3>
          <p style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
            Grille de 27 modèles GMM comparée à K-Means & CAH Ward, puis validée par 4 classifieurs en 5-fold CV.
          </p>
        </div>

        <div
          className="card"
          style={{ cursor: "pointer", borderTop: "3px solid var(--emerald)" }}
          onClick={() => navigate("/axe-2-equipes")}
        >
          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
            <span className="badge badge-emerald">Axe 2 • Macro-analyse</span>
            <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>Explorer →</span>
          </div>
          <h3 style={{ fontSize: 16, marginBottom: 4 }}>Styles Collectifs d'Équipes</h3>
          <p style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
            Agrégation pondérée par minutes sur 3 indices tactiques (Possession, Verticalité, Pressing Haut) et 5 algos comparés.
          </p>
        </div>

        <div
          className="card"
          style={{ cursor: "pointer", borderTop: "3px solid var(--amber)" }}
          onClick={() => navigate("/axe-3-recrutement")}
        >
          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
            <span className="badge badge-amber">Axe 3 • Recrutement</span>
            <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>Explorer →</span>
          </div>
          <h3 style={{ fontSize: 16, marginBottom: 4 }}>Tactical Fit, SHAP & Moneyball</h3>
          <p style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
            7 algorithmes évalués en 5-fold GroupKFold par club, explicabilité SHAP analytique et backtest sur 227 vrais transferts.
          </p>
        </div>
      </div>

      {/* Modèle Spatial 3D + Inspecteur de Rôle */}
      <div className="grid-main-side">
        <div className="card">
          <div className="card-head">
            <div>
              <div className="card-title">Cartographie Spatiale 3D — 9 Rôles GMM</div>
              <div className="card-caption">Positionnement moyen des centroïdes tactiques découverts dans l'espace PCA 7D</div>
            </div>
            <span className="badge badge-neutral mono">Three.js WebGL</span>
          </div>
          <Pitch3D
            roles={overview.roles}
            selectedRoleId={activeRole.cluster_id}
            onSelectRole={setSelectedRoleId}
          />
        </div>

        <div className="card">
          <div className="card-head">
            <div className="card-title">Inspecteur de Rôle Tactique</div>
            <span className="badge badge-blue mono">Cluster C{activeRole.cluster_id}</span>
          </div>

          <div
            style={{
              padding: "13px 15px",
              borderRadius: 9,
              background: "var(--bg-subtle)",
              borderLeft: `4px solid ${activeRole.color}`,
            }}
          >
            <div style={{ fontFamily: "var(--font-serif)", fontSize: 17, fontWeight: 700, marginBottom: 4 }}>
              {activeRole.name}
            </div>
            <p style={{ fontSize: 12.6, color: "var(--ink-secondary)", marginBottom: 10 }}>
              {activeRole.description}
            </p>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 14, fontSize: 12 }}>
              <span>Effectif train : <strong className="mono">{activeRole.count.toLocaleString("fr-FR")}</strong> ({activeRole.share_pct}%)</span>
              <span>Pureté moyenne : <strong className="mono">{activeRole.mean_purity_pct}%</strong></span>
              <span>Hybrides : <strong className="mono" style={{ color: "var(--amber)" }}>{activeRole.hybrid_pct}%</strong></span>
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
                <span style={{ width: 9, height: 9, borderRadius: "50%", background: r.color, flexShrink: 0 }} />
                <span>{r.short}</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Tableau synthèse des choix méthodologiques */}
      <div className="card">
        <div className="card-head">
          <div className="card-title">Tableau de Synthèse — Choix Méthodologiques et Justifications</div>
          <button type="button" className="btn btn-ghost" onClick={() => navigate("/validation")}>
            Voir les benchmarks complets →
          </button>
        </div>
        <div className="table-wrap">
          <table className="sci-table">
            <thead>
              <tr>
                <th>Axe / Étape</th>
                <th>Algorithmes comparés</th>
                <th>Modèle retenu</th>
                <th>Métrique clé</th>
                <th>Justification scientifique</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Réduction</strong></td>
                <td>36 variables brutes vs PCA</td>
                <td><strong>PCA (7 axes)</strong></td>
                <td className="mono">77,42 % variance</td>
                <td>Convergence exacte critère de Kaiser (λ&gt;1) et Analyse Parallèle de Horn (95e pct).</td>
              </tr>
              <tr>
                <td><strong>Axe 1a — Rôles</strong></td>
                <td>GMM (full/diag/tied), K-Means, CAH</td>
                <td><strong>GMM (full, K=9)</strong></td>
                <td className="mono">BIC 284 946 • 23,3 % hyb.</td>
                <td>Covariance complète capture des nuages elliptiques et fournit les probabilités d'hybridité.</td>
              </tr>
              <tr>
                <td><strong>Axe 1b — Validation</strong></td>
                <td>HistGB, LogReg, ExtraTrees, RF</td>
                <td><strong>HistGB + Temp. Scaling</strong></td>
                <td className="mono">91,48 % CV • LL 0,2296</td>
                <td>Meilleure Accuracy (97,71 % joueurs purs) et Log-Loss réduit de 25,2 % par calibration T=2,01.</td>
              </tr>
              <tr>
                <td><strong>Axe 2 — Équipes</strong></td>
                <td>K-Means, Spectral, GMM, CAH, BIRCH</td>
                <td><strong>K-Means (K=5)</strong></td>
                <td className="mono">99,3 / 100 • ARI 0,912</td>
                <td>Meilleure stabilité bootstrap en 3D et 5 centroïdes tactiques directement interprétables.</td>
              </tr>
              <tr>
                <td><strong>Axe 3 — Tactical Fit</strong></td>
                <td>LogReg, HGB, Hyb., RF, Kernel, kNN, Mah.</td>
                <td><strong>LogisticRegression + SHAP</strong></td>
                <td className="mono">AUC 0,820 • P@10 70,0 %</td>
                <td>Meilleure généralisation inter-clubs (GroupKFold) et explicabilité exacte validée sur 227 transferts.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
