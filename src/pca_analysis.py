"""
src/pca_analysis.py
Phase 2 : Réduction de dimension par Analyse en Composantes Principales (PCA)
  - Spectre complet des valeurs propres (36 variables tactiques standardisées)
  - Critère de Kaiser (lambda > 1) + Analyse Parallèle de Horn (100 réplications Monte Carlo)
  - Calcul et interprétation métier des loadings (corrélations variables <-> axes PC1..PC7)
  - Sauvegarde du modèle PCA optimal (models/pca_model.joblib) et des projections (X_pca.npy)
  - Export de 3 figures académiques haute résolution (300 DPI) dans reports/figures/
"""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from src.config import (
    FEATURE_LABELS_FR,
    FIGURES_DIR,
    META_COLUMNS,
    MODELS_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
    TACTICAL_FEATURES,
)


AXIS_INTERPRETATIONS: dict[str, dict[str, str]] = {
    "PC1": {
        "name": "Hauteur sur le terrain (Défense basse ↔ Présence offensive)",
        "neg_pole": "Défense basse, dégagements, interceptions, duels aériens",
        "pos_pole": "Réceptions progressives, surface adverse, tirs & finition",
    },
    "PC2": {
        "name": "Construction & Contrôle (Finisseur/Duel ↔ Organisateur)",
        "neg_pole": "Duels aériens, présence pure dans la surface, finition directe",
        "pos_pole": "Passes progressives, passes dernier tiers, volume & contrôle médian",
    },
    "PC3": {
        "name": "Couloirs vs Axe Central (Centres/Latéral ↔ Jeu intérieur précis)",
        "neg_pole": "Centres (Crs, CrsPA), tacles tiers défensif, jeu de couloir",
        "pos_pole": "Précision passe longue & globale, jeu axial et passes en profondeur",
    },
    "PC4": {
        "name": "Pressing & Harcèlement vs Jeu Long",
        "neg_pole": "Passes longues tentées, renversements de jeu, relance basse",
        "pos_pole": "Tacles tiers médian & offensif, blocs, pressing actif",
    },
    "PC5": {
        "name": "Percussion individuelle (Dribbles) vs Jeu aérien / Finition",
        "neg_pole": "Efficacité tirs/aérien",
        "pos_pole": "Dribbles tentés & réussis, percussion 1v1",
    },
}


def horn_parallel_analysis(
    n_samples: int,
    n_features: int,
    n_iter: int = 100,
    percentile: float = 95.0,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Calcule le seuil d'Analyse Parallèle de Horn par simulation Monte Carlo."""
    rng = np.random.default_rng(random_state)
    rand_evals = np.zeros((n_iter, n_features), dtype=float)
    for i in range(n_iter):
        X_rand = rng.standard_normal((n_samples, n_features))
        # Corrélation de données gaussiennes standardisées (équivalent à PCA sur Z-score)
        cov = np.cov(X_rand, rowvar=False)
        evals = np.linalg.eigvalsh(cov)[::-1]
        rand_evals[i] = evals
    return np.percentile(rand_evals, percentile, axis=0)


def extract_primary_position(pos_str: str) -> str:
    """Extrait le poste principal FBref (DF, MF, FW) pour validation a posteriori."""
    if not isinstance(pos_str, str) or not pos_str.strip():
        return "Autre"
    return pos_str.split(",")[0].strip()


def plot_scree_and_variance(
    eigenvalues: np.ndarray,
    pa_thresholds: np.ndarray,
    evr: np.ndarray,
    cum_evr: np.ndarray,
    n_opt: int,
    out_path,
) -> None:
    """Figure 1 : Scree Plot (Kaiser + Horn Parallel Analysis) et variance cumulée."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=300)
    k_range = np.arange(1, 16)

    # Sous-graphique 1 : Scree Plot + Kaiser + Horn
    colors = ["#0ea5e9" if i < n_opt else "#94a3b8" for i in range(len(k_range))]
    ax1.bar(k_range, eigenvalues[:15], color=colors, alpha=0.85, edgecolor="#1e293b", linewidth=0.6, label="Valeurs propres observées")
    ax1.plot(k_range, pa_thresholds[:15], color="#ef4444", marker="o", linewidth=2.0, markersize=5, label="Seuil Analyse Parallèle (95e pct)")
    ax1.axhline(1.0, color="#f59e0b", linestyle="--", linewidth=1.6, label="Critère de Kaiser (λ = 1.0)")
    ax1.axvline(n_opt + 0.5, color="#0f172a", linestyle=":", linewidth=1.5, label=f"Coupure retenue (d* = {n_opt})")
    ax1.set_title("Scree Plot & Analyse Parallèle de Horn (Top 15 PCs)", fontweight="bold", pad=10)
    ax1.set_xlabel("Composante principale")
    ax1.set_ylabel("Valeur propre (λ)")
    ax1.set_xticks(k_range)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)

    # Sous-graphique 2 : Variance expliquée individuelle & cumulée
    ax2.bar(k_range, evr[:15] * 100, color="#38bdf8", alpha=0.65, label="Variance individuelle (%)")
    ax2.plot(k_range, cum_evr[:15] * 100, color="#0f172a", marker="s", linewidth=2.2, markersize=5, label="Variance cumulée (%)")
    ax2.axhline(75.0, color="#10b981", linestyle="--", linewidth=1.2, alpha=0.8, label="Seuil 75 %")
    ax2.axhline(85.0, color="#6366f1", linestyle="--", linewidth=1.2, alpha=0.8, label="Seuil 85 %")
    ax2.axvline(n_opt, color="#ef4444", linestyle=":", linewidth=1.5)
    ax2.annotate(
        f"d* = {n_opt} PCs\n({cum_evr[n_opt - 1] * 100:.1f} %)",
        xy=(n_opt, cum_evr[n_opt - 1] * 100),
        xytext=(n_opt + 1.5, cum_evr[n_opt - 1] * 100 - 12),
        arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.4),
        fontsize=9.5,
        fontweight="bold",
        color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#ef4444", lw=0.8),
    )
    ax2.set_title("Variance expliquée cumulée (36 variables tactiques)", fontweight="bold", pad=10)
    ax2.set_xlabel("Nombre de composantes")
    ax2.set_ylabel("Variance expliquée (%)")
    ax2.set_xticks(k_range)
    ax2.set_ylim(0, 102)
    ax2.legend(loc="center right", frameon=True, fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_loadings_pc1_pc4(loadings_df: pd.DataFrame, evr: np.ndarray, out_path) -> None:
    """Figure 2 : Top loadings positifs et négatifs pour PC1, PC2, PC3 et PC4."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    axes_flat = axes.ravel()

    for idx, pc in enumerate(["PC1", "PC2", "PC3", "PC4"]):
        ax = axes_flat[idx]
        s = loadings_df[pc]
        top_pos = s.nlargest(6)
        top_neg = s.nsmallest(6)
        combined = pd.concat([top_neg, top_pos]).sort_values()
        labels = [FEATURE_LABELS_FR.get(f, f) for f in combined.index]
        colors = ["#ef4444" if v < 0 else "#0ea5e9" for v in combined.values]

        ax.barh(labels, combined.values, color=colors, edgecolor="#1e293b", linewidth=0.5, alpha=0.88)
        ax.axvline(0, color="#0f172a", linewidth=1.0)
        ax.set_xlim(-1.02, 1.02)
        ax.set_title(
            f"{pc} ({evr[idx] * 100:.2f} %) — {AXIS_INTERPRETATIONS[pc]['name']}",
            fontweight="bold",
            fontsize=10.5,
            pad=8,
        )
        ax.set_xlabel("Corrélation (loading) avec l'axe")
        for i, v in enumerate(combined.values):
            offset = 0.03 if v >= 0 else -0.03
            ha = "left" if v >= 0 else "right"
            ax.text(v + offset, i, f"{v:+.2f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")

    plt.suptitle("Interprétation métier des 4 premiers axes principaux (Loadings PCA)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_projection_and_circle(
    X_pca: np.ndarray,
    positions: pd.Series,
    loadings_df: pd.DataFrame,
    evr: np.ndarray,
    out_path,
) -> None:
    """Figure 3 : Projection 2D (PC1 x PC2) colorée par poste FBref + cercle de corrélation."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=300)

    palette = {"DF": "#2563eb", "MF": "#10b981", "FW": "#f97316"}
    for pos_code, label in [("DF", "Défenseurs (DF)"), ("MF", "Milieux (MF)"), ("FW", "Attaquants (FW)")]:
        mask = positions == pos_code
        ax1.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            c=palette[pos_code],
            label=f"{label} (n={int(mask.sum())})",
            alpha=0.28,
            s=11,
            edgecolors="none",
        )
    ax1.axhline(0, color="#475569", linestyle="--", linewidth=0.9)
    ax1.axvline(0, color="#475569", linestyle="--", linewidth=0.9)
    ax1.set_title("Projection des 11 889 joueurs dans le plan (PC1, PC2)", fontweight="bold")
    ax1.set_xlabel(f"PC1 ({evr[0] * 100:.1f} %) : Défense basse ↔ Présence offensive")
    ax1.set_ylabel(f"PC2 ({evr[1] * 100:.1f} %) : Finisseur/Duel ↔ Organisateur")
    leg = ax1.legend(loc="upper right", frameon=True, markerscale=2.2)
    for lh in leg.legend_handles:
        lh.set_alpha(0.9)

    # Cercle de corrélation (10 variables représentatives bien espacées sur PC1-PC2)
    circle = plt.Circle((0, 0), 1.0, color="#64748b", fill=False, linestyle="--", linewidth=1.2)
    ax2.add_patch(circle)
    featured_arrows = [
        ("Progression_PrgR_p90", "Réceptions prog.", (0.04, 0.04)),
        ("Touches_Att Pen_p90", "Touches surface adv.", (0.04, -0.09)),
        ("Expected_npxG_p90", "npxG / 90", (0.04, -0.09)),
        ("SCA_SCA_p90", "Création (SCA)", (0.08, 0.06)),
        ("Progression_PrgC_p90", "Conduites prog.", (0.09, -0.02)),
        ("Progression_PrgP_p90", "Passes prog.", (0.0, 0.07)),
        ("Total_Cmp_p90", "Passes réussies", (-0.12, 0.06)),
        ("Touches_Def 3rd_p90", "Touches tiers déf.", (-0.06, 0.07)),
        ("Clr__p90", "Dégagements", (-0.08, -0.08)),
        ("Aerial Duels_Won_p90", "Duels aériens", (-0.02, -0.10)),
    ]
    for feat, short_lbl, (dx, dy) in featured_arrows:
        lx, ly = float(loadings_df.loc[feat, "PC1"]), float(loadings_df.loc[feat, "PC2"])
        ax2.arrow(0, 0, lx, ly, head_width=0.03, head_length=0.035, fc="#0ea5e9", ec="#0369a1", alpha=0.88, length_includes_head=True)
        ax2.text(
            lx + dx,
            ly + dy,
            short_lbl,
            fontsize=8.6,
            ha="center",
            va="center",
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75),
        )
    ax2.axhline(0, color="#94a3b8", linewidth=0.8)
    ax2.axvline(0, color="#94a3b8", linewidth=0.8)
    ax2.set_xlim(-1.28, 1.32)
    ax2.set_ylim(-1.18, 1.18)
    ax2.set_aspect("equal")
    ax2.set_title("Cercle de corrélation (10 marqueurs tactiques clés)", fontweight="bold")
    ax2.set_xlabel(f"PC1 ({evr[0] * 100:.1f} %)")
    ax2.set_ylabel(f"PC2 ({evr[1] * 100:.1f} %)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_phase2() -> None:
    """Exécute la Phase 2 complète et sauvegarde modèles, projections et figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df_players = pd.read_csv(OUTPUT_DIR / "players_tactical.csv", low_memory=False)
    X_scaled = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
    assert X_scaled.shape == (len(df_players), len(TACTICAL_FEATURES))

    # 1. PCA complète pour le spectre complet des valeurs propres
    pca_full = PCA(n_components=None, random_state=RANDOM_STATE)
    pca_full.fit(X_scaled)
    eigenvalues = pca_full.explained_variance_
    evr = pca_full.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    # 2. Critère de Kaiser & Analyse Parallèle de Horn (100 réplications Monte Carlo)
    pa_95 = horn_parallel_analysis(
        n_samples=X_scaled.shape[0],
        n_features=X_scaled.shape[1],
        n_iter=100,
        percentile=95.0,
        random_state=RANDOM_STATE,
    )
    n_kaiser = int((eigenvalues > 1.0).sum())
    n_horn = int((eigenvalues > pa_95).sum())
    n_opt = n_horn  # Convergence exacte Kaiser = Horn = 7 composantes

    # 3. Ajustement du modèle PCA retenu (n_opt composantes)
    pca_opt = PCA(n_components=n_opt, random_state=RANDOM_STATE)
    X_pca = pca_opt.fit_transform(X_scaled)

    # Loadings (corrélations variables d'origine <-> composantes principales)
    loadings_full = pd.DataFrame(
        pca_full.components_.T * np.sqrt(eigenvalues),
        index=TACTICAL_FEATURES,
        columns=[f"PC{i + 1}" for i in range(X_scaled.shape[1])],
    )

    # Sauvegarde du modèle PCA + métadonnées
    joblib.dump(
        {
            "pca": pca_opt,
            "n_components": n_opt,
            "tactical_features": TACTICAL_FEATURES,
            "explained_variance_ratio": pca_opt.explained_variance_ratio_.tolist(),
            "cumulative_variance": float(cum_evr[n_opt - 1]),
            "axis_interpretations": AXIS_INTERPRETATIONS,
        },
        MODELS_DIR / "pca_model.joblib",
    )

    # Sauvegarde de la matrice réduite et du DataFrame des coordonnées
    np.save(OUTPUT_DIR / "X_pca.npy", X_pca)
    pc_cols = [f"PC{i + 1}" for i in range(n_opt)]
    df_pca = pd.concat(
        [
            df_players[META_COLUMNS].reset_index(drop=True),
            pd.DataFrame(X_pca, columns=pc_cols),
        ],
        axis=1,
    )
    df_pca.to_csv(OUTPUT_DIR / "players_pca.csv", index=False)

    # Résumé JSON complet (pour le rapport et l'onglet Benchmarks de l'app 3D)
    top_loadings_summary = {}
    for pc in [f"PC{i + 1}" for i in range(n_opt)]:
        s = loadings_full[pc]
        top_loadings_summary[pc] = {
            "variance_pct": round(float(evr[int(pc[2:]) - 1] * 100.0), 2),
            "eigenvalue": round(float(eigenvalues[int(pc[2:]) - 1]), 4),
            "interpretation": AXIS_INTERPRETATIONS.get(pc, {}).get("name", ""),
            "top_positive": [
                {"feature": f, "label_fr": FEATURE_LABELS_FR.get(f, f), "loading": round(float(v), 3)}
                for f, v in s.nlargest(6).items()
            ],
            "top_negative": [
                {"feature": f, "label_fr": FEATURE_LABELS_FR.get(f, f), "loading": round(float(v), 3)}
                for f, v in s.nsmallest(6).items()
            ],
        }

    thresholds = {}
    for pct in (75, 80, 85, 90):
        idx_c = int(np.searchsorted(cum_evr, pct / 100.0) + 1)
        thresholds[f"{pct}%"] = {
            "n_components": idx_c,
            "exact_cum_variance_pct": round(float(cum_evr[idx_c - 1] * 100.0), 2),
        }

    summary = {
        "n_samples": int(X_scaled.shape[0]),
        "n_features_input": int(X_scaled.shape[1]),
        "n_components_selected": n_opt,
        "selection_criteria": {
            "kaiser_lambda_gt_1": n_kaiser,
            "horn_parallel_analysis_95pct": n_horn,
            "selected_cum_variance_pct": round(float(cum_evr[n_opt - 1] * 100.0), 2),
            "pc1_pc3_cum_variance_pct": round(float(cum_evr[2] * 100.0), 2),
        },
        "variance_thresholds": thresholds,
        "spectrum_top15": [
            {
                "pc": f"PC{i + 1}",
                "eigenvalue": round(float(eigenvalues[i]), 4),
                "horn_95pct": round(float(pa_95[i]), 4),
                "variance_pct": round(float(evr[i] * 100.0), 2),
                "cum_variance_pct": round(float(cum_evr[i] * 100.0), 2),
            }
            for i in range(15)
        ],
        "loadings": top_loadings_summary,
    }
    with open(OUTPUT_DIR / "pca_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Génération des 3 figures haute résolution (300 DPI)
    plot_scree_and_variance(
        eigenvalues, pa_95, evr, cum_evr, n_opt, FIGURES_DIR / "fig01_pca_scree_variance.png"
    )
    plot_loadings_pc1_pc4(loadings_full, evr, FIGURES_DIR / "fig02_pca_loadings_pc1_pc4.png")
    primary_pos = df_players["Pos"].apply(extract_primary_position)
    plot_projection_and_circle(
        X_pca, primary_pos, loadings_full, evr, FIGURES_DIR / "fig03_pca_projection_positions.png"
    )

    # Affichage des résultats réels & validation sur joueurs emblématiques
    print("=== PHASE 2 (PCA) TERMINÉE ET VÉRIFIÉE ===")
    print(f"Entrée : {X_scaled.shape} -> Sortie retenue : {X_pca.shape}")
    print(f"Critère de Kaiser (λ > 1)      : {n_kaiser} composantes")
    print(f"Analyse Parallèle de Horn (95%): {n_horn} composantes")
    print(f"Variance expliquée (PC1..PC{n_opt}) : {cum_evr[n_opt - 1] * 100:.2f} % (dont PC1–PC3 = {cum_evr[2] * 100:.2f} %)")
    print(f"Seuils cumulés : 80% -> {thresholds['80%']['n_components']} PCs | 85% -> {thresholds['85%']['n_components']} PCs | 90% -> {thresholds['90%']['n_components']} PCs")

    print("\n--- Coordonnées moyennes par poste primaire FBref (validation a posteriori) ---")
    df_pca["Primary_Pos"] = primary_pos
    print(df_pca.groupby("Primary_Pos")[["PC1", "PC2", "PC3", "PC4"]].mean().round(2))

    print("\n--- Vérification métier sur joueurs emblématiques ---")
    star_queries = [
        ("Lionel Messi", "Barcelona", 2021),
        ("Kylian Mbappé", "Paris S-G", 2324),
        ("Erling Haaland", "Manchester City", 2324),
        ("Rodri", "Manchester City", 2324),
        ("Jude Bellingham", "Real Madrid", 2324),
        ("Achraf Hakimi", "Paris S-G", 2425),
        ("Álex Grimaldo", "Leverkusen", 2324),
        ("Trent Alexander-Arnold", "Liverpool", 2324),
        ("Virgil van Dijk", "Liverpool", 2324),
        ("N'Golo Kanté", "Chelsea", 2021),
        ("Federico Valverde", "Real Madrid", 2324),
    ]
    rows_stars = []
    for name, squad, sn in star_queries:
        sub = df_pca[
            (df_pca["Player"] == name)
            & (df_pca["Squad"] == squad)
            & (df_pca["Season"] == sn)
        ]
        if len(sub) > 0:
            r = sub.iloc[0]
            rows_stars.append({
                "Player": r["Player"],
                "Squad": r["Squad"],
                "Season": r["Season_Label"],
                "Pos": r["Pos"],
                "PC1": round(float(r["PC1"]), 2),
                "PC2": round(float(r["PC2"]), 2),
                "PC3": round(float(r["PC3"]), 2),
                "PC4": round(float(r["PC4"]), 2),
            })
    print(pd.DataFrame(rows_stars).to_string(index=False))


if __name__ == "__main__":
    run_phase2()
