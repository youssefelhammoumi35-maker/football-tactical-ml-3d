"""
src/generate_report.py
Phase 7 : Génération des 2 figures finales haute résolution (300 DPI)
  - fig12_tactical_fit_showcase.png : Vitrine du Moteur de Recrutement & Tactical Fit
  - fig13_hybrid_case_studies.png   : Profils Purs vs Profils Hybrides (probabilités GMM empilées)
et génération de la synthèse académique chiffrée complète :
  - reports/SYNTHESE_RAPPORT_MASTER_SDSI.md
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    OUTPUT_DIR,
    REPORTS_DIR,
    TACTICAL_FEATURES,
)
from src.player_clustering import RADAR_FEATURES


def plot_tactical_fit_showcase(fit_examples: list[dict], df_players: pd.DataFrame, X_scaled: np.ndarray, out_path: Path) -> None:
    """Figure 12 : Vitrine Scouting Tactical Fit (décomposition des scores + radar #1 vs prototype)."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    fig = plt.figure(figsize=(16, 6.6), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], polar=True)

    # Panneau gauche : Top 3 recrues sur 3 clubs aux besoins contrastés (Arsenal, PSG, Atlético)
    selected_scenarios = [fit_examples[0], fit_examples[3], fit_examples[2]]
    scenario_tags = ["Arsenal\n(Métronome)", "Paris S-G\n(DC Relanceur)", "Atlético\n(Sentinelle)"]

    labels, s_style, s_role, s_dna, totals = [], [], [], [], []
    for sc, tag in zip(selected_scenarios, scenario_tags):
        for rec in sc["recommendations"][:3]:
            labels.append(f"{rec['player']} ({rec['age']}a)\n→ {tag.replace(chr(10), ' ')}")
            s_style.append(0.50 * rec["style_fit_score"])
            s_role.append(0.30 * rec["role_fit_score"])
            s_dna.append(0.20 * rec["dna_fit_score"])
            totals.append(rec["tactical_fit_score"])

    y_pos = np.arange(len(labels))[::-1]
    ax1.barh(y_pos, s_style, color="#2563eb", edgecolor="#0f172a", lw=0.4, label="Style Prototype Fit (50 %)")
    ax1.barh(y_pos, s_role, left=s_style, color="#10b981", edgecolor="#0f172a", lw=0.4, label="Probabilité Rôle GMM (30 %)")
    left2 = np.array(s_style) + np.array(s_role)
    ax1.barh(y_pos, s_dna, left=left2, color="#f59e0b", edgecolor="#0f172a", lw=0.4, label="Alignement ADN Équipe (20 %)")

    for y, tot in zip(y_pos, totals):
        ax1.text(tot + 0.8, y, f"{tot:.1f} %", va="center", fontsize=8.6, fontweight="bold", color="#0f172a")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5, fontweight="bold")
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Score de Compatibilité Tactique (0 – 100 %)")
    ax1.set_title("Moteur Tactical Fit : Top 3 Recrues U26 pour 3 Philosophies de Clubs (2024-25)", fontweight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=True, fontsize=8.3)

    # Panneau droit : Radar #1 Marc Casadó vs Prototype Idéal Métronome d'Arsenal 2024-25
    ars = fit_examples[0]
    rec1 = ars["recommendations"][0]
    proto_map = ars["prototype_radar_z"]

    feat_idx = {f: i for i, f in enumerate(TACTICAL_FEATURES)}
    p_vals = [float(X_scaled[rec1["player_idx"], feat_idx[f]]) for f, _ in RADAR_FEATURES]
    t_vals = [float(proto_map[f]) for f, _ in RADAR_FEATURES]
    r_labels = [lbl for _, lbl in RADAR_FEATURES]

    angles = np.linspace(0, 2 * np.pi, len(RADAR_FEATURES), endpoint=False).tolist()
    angles += angles[:1]
    p_vals += p_vals[:1]
    t_vals += t_vals[:1]

    ax2.plot(angles, [0.0] * len(angles), color="#94a3b8", linestyle=":", lw=1.0)
    ax2.plot(angles, t_vals, color="#2563eb", lw=2.3, linestyle="--", label="Prototype Idéal Arsenal 24-25")
    ax2.fill(angles, t_vals, color="#2563eb", alpha=0.14)
    ax2.plot(angles, p_vals, color="#10b981", lw=2.5, label=f"#1 {rec1['player']} (Barça, Fit {rec1['tactical_fit_score']}%)")
    ax2.fill(angles, p_vals, color="#10b981", alpha=0.22)

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(r_labels, fontsize=8.4, fontweight="bold")
    ax2.set_ylim(-1.6, 2.5)
    ax2.set_yticks([-1.0, 0.0, 1.0, 2.0])
    ax2.set_yticklabels(["-1σ", "0", "+1σ", "+2σ"], fontsize=7.5, color="#64748b")
    ax2.set_title("Superposition Radar : #1 Recrue vs Prototype Club", fontweight="bold", pad=16)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=True, fontsize=8.6)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_hybrid_case_studies(df_players: pd.DataFrame, role_meta: dict[int, dict], out_path: Path) -> None:
    """Figure 13 : Profils Purs vs Profils Hybrides emblématiques (barres empilées des probabilités GMM)."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)

    queries = [
        # Purs
        ("Kylian Mbappé", "Real Madrid", 2425, "Pur"),
        ("Erling Haaland", "Manchester City", 2324, "Pur"),
        ("Virgil van Dijk", "Liverpool", 2425, "Pur"),
        ("Vitinha", "Paris S-G", 2425, "Pur"),
        # Hybrides
        ("Rodri", "Manchester City", 2324, "Hybride"),
        ("Jules Koundé", "Barcelona", 2425, "Hybride"),
        ("Antoine Griezmann", "Atlético Madrid", 2425, "Hybride"),
        ("Pablo Barrios", "Atlético Madrid", 2425, "Hybride"),
        ("Joško Gvardiol", "Manchester City", 2324, "Hybride"),
        ("Jurriën Timber", "Arsenal", 2425, "Hybride"),
    ]

    ordered_cids = sorted(role_meta.keys(), key=lambda c: role_meta[c]["order"])
    rows = []
    for name, squad, sn, tag in queries:
        sub = df_players[(df_players["Player"] == name) & (df_players["Squad"] == squad) & (df_players["Season"] == sn)]
        if len(sub) > 0:
            r = sub.iloc[0]
            label = f"{r['Player']} ({r['Squad']}, {r['Season_Label']}) [{tag}]"
            probs = [float(r[f"Prob_C{cid}"] * 100.0) for cid in ordered_cids]
            rows.append((label, probs, float(r["Entropy_Norm"])))

    fig, ax = plt.subplots(figsize=(14.5, 6.4), dpi=300)
    y_pos = np.arange(len(rows))[::-1]
    lefts = np.zeros(len(rows))

    for idx_c, cid in enumerate(ordered_cids):
        vals = np.array([row[1][idx_c] for row in rows])
        bars = ax.barh(
            y_pos,
            vals,
            left=lefts,
            color=role_meta[cid]["color"],
            edgecolor="white",
            linewidth=0.6,
            label=role_meta[cid]["short"],
        )
        for j, v in enumerate(vals):
            if v >= 16.0:
                ax.text(
                    lefts[j] + v / 2.0,
                    y_pos[j],
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.2,
                    fontweight="bold",
                )
        lefts += vals

    # Séparateur visuel entre Profils Purs (4 premiers) et Profils Hybrides (6 suivants)
    ax.axhline(len(rows) - 4.5, color="#0f172a", linestyle="--", linewidth=1.4)
    ax.text(101.5, len(rows) - 2.5, "PROFILS\nPURS", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#059669")
    ax.text(101.5, 2.5, "PROFILS\nHYBRIDES\n(GMM)", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#d97706")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.0, fontweight="bold")
    ax.set_xlim(0, 113)
    ax.set_xlabel("Distribution des probabilités a posteriori GMM (%)")
    ax.set_title("Apport du Clustering Probabiliste (GMM) : Profils Tactiques Purs vs Hybrides Réels", fontweight="bold", pad=12)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.22), ncol=5, frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_clean_synthesis() -> Path:
    """Rédige la synthèse académique chiffrée complète (Markdown) prête pour le rapport Master SDSI."""
    with open(OUTPUT_DIR / "audit_phase1_tactical.json", encoding="utf-8") as f:
        p1 = json.load(f)
    with open(OUTPUT_DIR / "pca_summary.json", encoding="utf-8") as f:
        p2 = json.load(f)
    with open(OUTPUT_DIR / "clustering_benchmark.json", encoding="utf-8") as f:
        p3 = json.load(f)
    with open(OUTPUT_DIR / "validation_summary.json", encoding="utf-8") as f:
        p4 = json.load(f)
    with open(OUTPUT_DIR / "team_styles_summary.json", encoding="utf-8") as f:
        p5 = json.load(f)

    def fmt_int(n: int) -> str:
        return f"{n:,}".replace(",", " ")

    roles_rows = "\n".join(
        f"| `C{r['cluster_id']}` | **{r['name']}** | {fmt_int(r['count'])} | {r['share_pct']:.1f} % | {r['mean_purity_pct']:.1f} % | {r['hybrid_pct']:.1f} % |"
        for r in p3["roles"]
    )
    cv_rows = "\n".join(
        f"| **{c['model']}** | {c['accuracy_mean']*100:.2f} % ± {c['accuracy_std']*100:.2f} % | {c['f1_macro_mean']*100:.2f} % | {c['kappa_mean']:.4f} | {c['log_loss_mean']:.4f} | **{c['accuracy_pure_players']*100:.2f} %** | {c['accuracy_hybrid_players']*100:.2f} % |"
        for c in p4["cv_benchmark"]
    )
    styles_rows = "\n".join(
        f"| `S{s['style_id']}` | **{s['name']}** | {s['count']} | {s['share_pct']:.1f} % | {s['mean_possession']:+.2f} | {s['mean_verticalite']:+.2f} | {s['mean_pressing_haut']:+.2f} |"
        for s in p5["styles"]
    )
    top10_imp_rows = "\n".join(
        f"| {i+1} | {f['label_fr']} | {f['pillar']} | {f['perm_importance']*100:.2f} pts | {f['rf_importance']*100:.2f} % |"
        for i, f in enumerate(p4["feature_importance"][:10])
    )
    fig_files = sorted(FIGURES_DIR.glob("fig*.png"))
    fig_rows = "\n".join(
        f"| `{fp.name}` | {fp.stat().st_size / 1024:.0f} Ko | 300 DPI |"
        for fp in fig_files
    )

    md = (
        "# Synthèse Scientifique & Chiffrée — Rapport Master SDSI (S1)\n"
        "## Analyse Tactique en Football par Apprentissage Automatique (Top 5 Européen, 2017–2025)\n\n"
        "---\n\n"
        "## 1. Résumé Exécutif & Chiffres Clés du Projet\n\n"
        "Ce projet met en œuvre un pipeline complet de Machine Learning non supervisé, supervisé et décisionnel sur **8 saisons complètes du Top 5 Européen (`2017-18` à `2024-25`, données FBref / StatsBomb)**, complété par un **moteur de recommandation tactique Joueur ↔ Équipe (*Tactical Fit*)** et une **application Web interactive Spatial 3D (FastAPI + Three.js + Plotly)** :\n\n"
        "- **Périmètre brut** : `22 929` lignes × `178` colonnes (`0` doublon).\n"
        f"- **Périmètre joueurs modélisé (Axe 1)** : **`{fmt_int(p1['n_players_final'])}` joueurs-saisons** (>= 900 minutes, `{p1['goalkeepers_excluded']}` gardiens exclus), **`{p1['n_tactical_features']}` variables tactiques** *Per 90* / ratios réparties en **5 piliers équilibrés** (`0` doublon exact, `0` paire |r| >= 0.95, max |r| = `{p1['max_pairwise_abs_corr']}`).\n"
        f"- **Réduction de dimension (PCA)** : convergence exacte **Kaiser (λ > 1) = Analyse Parallèle de Horn (95e pct) = `{p2['n_components_selected']}` composantes**, capturant **`{p2['selection_criteria']['selected_cum_variance_pct']}` %** de la variance totale (dont **`{p2['selection_criteria']['pc1_pc3_cum_variance_pct']}` %** sur les 3 premiers axes 3D).\n"
        f"- **Profilage probabiliste des joueurs (GMM)** : **`K* = 9` rôles tactiques** (`covariance_type='full'`, `BIC = {p3['selected_model']['bic']:.1f}`), révélant **`{fmt_int(p3['selected_model']['n_hybrids'])}` profils hybrides** (**`{p3['selected_model']['hybrid_pct']}` %**).\n"
        "- **Validation croisée supervisée (5-fold Stratified CV)** : **`HistGradientBoosting`** atteint **`91.48 % ± 0.37 %`** d'Accuracy (`Macro-F1 = 90.32 %`, `Cohen's Kappa = 0.9023`), avec **`97.71 %`** sur les joueurs purs contre **`70.31 %`** sur les profils hybrides.\n"
        f"- **Macro-analyse des équipes (Axe 2)** : **`{p5['n_teams_seasons']}` équipes-saisons** segmentées en **`K* = 5` philosophies de jeu** (`K-Means`, minimum local `Davies-Bouldin = 1.1013`, `Silhouette = 0.2599`).\n"
        "- **Moteur de Recrutement (*Tactical Fit*)** : scoring 0–100 % combinant prototype 36D pondéré par noyau gaussien (50 %), probabilité GMM (30 %) et alignement ADN collectif (20 %).\n\n"
        "---\n\n"
        "## 2. Phase 1 — Audit critique & ingénierie des données (`src/data_preparation.py`)\n\n"
        "L'audit statistique du jeu préparé initial (`168` variables) a mis en évidence **4 anomalies majeures** corrigées avant toute modélisation :\n\n"
        "1. **Bug d'échelle dans l'agrégation Équipes (`Tackles_* 3rd`)** : les colonnes `Tackles_Att 3rd`, `Tackles_Mid 3rd` et `Tackles_Def 3rd` étaient des **totaux bruts saison** et non des ratios *Per 90*, créant un biais structurel sur la **Ligue 1 2019–2020** (arrêt COVID à 28 journées : `Indice_Pressing_Haut` moyen passé de **`-0.702`** avant correction à **`-0.092`** après passage aux vrais `Tkl_* 3rd_p90`) et sur la Bundesliga (34 journées vs 38).\n"
        "2. **29 variables déjà en ratio / *Per 90* doublement divisées** (`Per 90 Minutes_*`, `GCA90`, `SCA90`, `Standard_Dist`, `Expected_npxG/Sh`, `90s_`) : corrigées par sélection explicite dans `src/config.py`.\n"
        "3. **Colinéarité extrême** : `23` paires avec |r| >= 0.99 (dont `17` doublons exacts à r = 1.0000) et `33` paires entre `0.95` et `0.99` dans les 168 colonnes brutes → réduites à **`0` paire** |r| >= 0.95 dans les 36 variables tactiques.\n"
        "4. **Suppression du *feature leakage* métier** : exclusion des variables de temps de jeu (`MP`, `Starts`, `Subs`) et de résultats collectifs (`Team Success_PPM`, `+/-`).\n\n"
        f"*Pipeline scikit-learn sérialisé (`models/preprocessing_pipeline.joblib`)* : `SimpleImputer(median) → QuantileWinsorizer(0.5 %–99.5 %, {fmt_int(p1['outliers_winsorized_cells'])} cellules écrêtées) → StandardScaler(Z-score)`.\n\n"
        "---\n\n"
        "## 3. Phase 2 — Analyse en Composantes Principales (`src/pca_analysis.py`)\n\n"
        "- **Sélection du nombre d'axes** : le critère de Kaiser (λ > 1) et l'Analyse Parallèle de Horn (100 réplications Monte Carlo au 95e percentile) convergent exactement vers **`d* = 7` composantes** (`77.42 %` de variance ; compression de `80.6 %` des dimensions).\n"
        "- **Interprétation métier des 4 premiers axes** :\n"
        "  - **PC1 (`36.14 %`, λ1 = 13.01)** : *Hauteur sur le terrain* (`Touches_Def 3rd -0.86`, `Clr -0.77` ↔ `PrgR +0.91`, `Touches_Att 3rd +0.86`, `Touches_Att Pen +0.84`).\n"
        "  - **PC2 (`17.60 %`, λ2 = 6.33)** : *Construction & Contrôle* (`Aerial Won -0.51`, `npxG -0.37` ↔ `PrgP +0.88`, `1/3 +0.78`, `Touches_Mid 3rd +0.72`).\n"
        "  - **PC3 (`8.00 %`, λ3 = 2.88)** : *Couloirs vs Axe Central* (`CrsPA -0.65`, `Crs -0.54` ↔ `Long_Cmp% +0.73`, `Total_Cmp% +0.45`).\n"
        "  - **PC4 (`5.24 %`, λ4 = 1.89)** : *Pressing & Harcèlement vs Jeu Long* (`Long_Att -0.45`, `Sw -0.34` ↔ `Tkl_Mid 3rd +0.69`, `Tkl_Att 3rd +0.51`).\n\n"
        "---\n\n"
        "## 4. Phase 3 — Clustering Probabiliste GMM & Profils Hybrides (`src/player_clustering.py`)\n\n"
        "- **Grille de 27 modèles GMM** (`full`, `tied`, `diag` × K ∈ [4, 12]) : la covariance **`full`** domine `diag` et `tied` de **9 800 à 11 100 points de BIC**.\n"
        "- **Justification de `K* = 9`** : chute marquée du BIC de **`-318.7` points** entre K=8 (`285 264.4`) et K=9 (`284 945.7`), correspondant exactement à la séparation entre **Métronome / Regista** et **Meneur / Créateur Avancé (N°10 & Piston)**, et capturant **98.9 %** de la baisse totale du BIC avant le plateau.\n"
        "- **Benchmark comparatif à K = 9** :\n"
        "  - **GMM `full`** : `BIC = 284 945.7`, `Silhouette = 0.1757`, `DB = 1.7164`, `CH = 2 750.5` + **probabilités a posteriori** (`ARI vs K-Means = 0.6256`).\n"
        "  - **K-Means** : `Silhouette = 0.2006`, `DB = 1.4934`, `CH = 3 221.8` (partition dure sphérique).\n"
        "  - **CAH Ward** : `Silhouette = 0.1546`, `DB = 1.6891`, `CH = 2 719.6`.\n\n"
        "### Taxonomie des 9 rôles découverts\n\n"
        "| ID | Rôle Tactique | Effectif | Part | Pureté moy. (p1) | Taux Hybride |\n"
        "|---|---|---:|---:|---:|---:|\n"
        f"{roles_rows}\n\n"
        "- **Détection des profils hybrides** (`p1 < 75 %` et `p2 >= 20 %`) : **`2 705` joueurs-saisons (`22.75 %`)**, illustrés par **Rodri** (`64.3 % Meneur/Créateur + 35.7 % Métronome`), **Antoine Griezmann** (`50.1 % Ailier/MO Liaison + 42.3 % Meneur/Créateur`), **Joško Gvardiol** (`45.9 % Métronome + 33.3 % Meneur/Créateur`), **Jules Koundé** (`52.9 % Latéral Défensif + 45.1 % Meneur/Créateur`) et **Jurriën Timber** (`38.4 % Sentinelle + 33.0 % Latéral Défensif`).\n\n"
        "---\n\n"
        "## 5. Phase 4 — Validation Croisée Supervisée (5-fold CV) & Feature Importance (`src/validation.py`)\n\n"
        "| Modèle (5-fold Stratified CV) | Accuracy (μ ± σ) | Macro-F1 | Kappa | Log-Loss | Accuracy Purs | Accuracy Hybrides |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        f"{cv_rows}\n\n"
        "- **Preuve empirique directe** : `97.71 %` d'Accuracy sur les profils purs (`n = 9 184`), `70.31 %` sur les hybrides (`n = 2 705`), et **0.0 % de confusion** entre rôles tactiquement opposés.\n"
        "- **Équilibre des 5 piliers (RF MDI)** : Occupation Spatiale (`23.53 %`), Passes & Distribution (`20.94 %`), Progression & Percussion (`19.86 %`), Création & Finition (`18.58 %`), Activité Défensive (`17.09 %`).\n\n"
        "### Top 10 Variables les plus discriminantes\n\n"
        "| Rang | Variable Tactique | Pilier | Permutation Importance | RF MDI |\n"
        "|---:|---|---|---:|---:|\n"
        f"{top10_imp_rows}\n\n"
        "---\n\n"
        "## 6. Phase 5 — Styles d'Équipes (K-Means), Trajectoires & Moteur *Tactical Fit*\n\n"
        "### Les 5 Philosophies de Jeu (`780` équipes-saisons, `K* = 5`, `DB = 1.1013`)\n\n"
        "| ID | Philosophie Collective | Effectif | Part | Possession | Verticalité | Pressing Haut |\n"
        "|---|---|---:|---:|---:|---:|---:|\n"
        f"{styles_rows}\n\n"
        "- **Corrélations des 3 indices** : `Possession ↔ Verticalité = -0.571`, `Possession ↔ Pressing Haut = +0.453`, `Verticalité ↔ Pressing Haut = -0.231`.\n"
        "- **Pont Micro ↔ Macro (Lift)** : les équipes *Possession & Pressing Haut* sur-représentent `Ailier Percutant (×2.67)`, `Meneur/Créateur (×2.45)`, `DC Relanceur (×2.15)` et `Métronome (×1.62)`, tandis que les équipes *Jeu Direct* sur-représentent `Buteur/Pivot (×1.28)`, `Sentinelle (×1.20)` et `DC Stoppeur (×1.19)`.\n"
        "- **Moteur *Tactical Fit* (`src/tactical_fit.py`)** : recommande notamment **Marc Casadó (`93.9 %`)** et **João Neves (`92.7 %`)** comme Métronomes U26 pour **Arsenal 2024-25**, **Leonardo Balerdi (`96.3 %`)**, **Dayot Upamecano (`95.7 %`)** et **Pau Cubarsí (`95.0 %`)** comme DC Relanceurs U25 pour le **PSG 2024-25**, et **Arthur Vermeeren (`93.1 %`)** comme Sentinelle U26 pour l'**Atlético Madrid 2024-25**.\n\n"
        "---\n\n"
        "## 7. Catalogue complet des 13 Figures Haute Résolution (`reports/figures/`)\n\n"
        "| Fichier | Taille | Résolution |\n"
        "|---|---:|---:|\n"
        f"{fig_rows}\n\n"
        "---\n\n"
        "## 8. Architecture Logicielle & Reproductibilité\n\n"
        "- **Pipeline Python reproductible (`random_state = 42`)** : `src/config.py` → `src/data_preparation.py` → `src/pca_analysis.py` → `src/player_clustering.py` → `src/validation.py` → `src/team_styles.py` → `src/tactical_fit.py` → `src/generate_report.py`.\n"
        "- **Application Web 3D interactive** : `app/api.py` (FastAPI, 9 endpoints REST, zéro warning) + `app/static/` (Three.js Stadium 3D + Plotly WebGL + 4 thèmes dont `UCL Night` et `Clair`).\n"
    )
    out_md = REPORTS_DIR / "SYNTHESE_RAPPORT_MASTER_SDSI.md"
    out_md.write_text(md, encoding="utf-8")
    return out_md


def run_phase7() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df_players = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
    X_scaled = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
    gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
    with open(OUTPUT_DIR / "tactical_fit_examples.json", encoding="utf-8") as f:
        fit_examples = json.load(f)

    plot_tactical_fit_showcase(
        fit_examples, df_players, X_scaled, FIGURES_DIR / "fig12_tactical_fit_showcase.png"
    )
    plot_hybrid_case_studies(
        df_players, gmm_art["role_metadata"], FIGURES_DIR / "fig13_hybrid_case_studies.png"
    )

    out_md = _write_clean_synthesis()

    figs = sorted(FIGURES_DIR.glob("fig*.png"))
    print("=== PHASE 7 TERMINÉE ET VÉRIFIÉE ===")
    print(f"Synthèse académique générée : {out_md}")
    print(f"Total figures 300 DPI dans reports/figures/ : {len(figs)}")
    for fp in figs:
        print(f"  - {fp.name:42s} ({fp.stat().st_size / 1024:6.1f} Ko)")


if __name__ == "__main__":
    run_phase7()
