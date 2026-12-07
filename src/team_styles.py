"""
src/team_styles.py
Phase 5A : Macro-analyse des styles d'équipes (K-Means sur 780 équipes-saisons, 2017-2025)
  - Validation statistique des 3 indices composites (Possession, Verticalité, Pressing Haut)
  - Optimisation K-Means (K in [2, 8]) : Coude (Inertie), Silhouette, Davies-Bouldin, Calinski-Harabasz
  - Sélection justifiée K* = 5 philosophies de jeu (coude + minimum local Davies-Bouldin = 1.1013)
  - Analyse des trajectoires tactiques 2017-2025 des grands clubs européens
  - Pont Axe 1 <-> Axe 2 : composition en rôles GMM selon le style d'équipe
  - Sauvegarde modèle (models/kmeans_team_styles.joblib) + 3 figures 300 DPI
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
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.config import FIGURES_DIR, MODELS_DIR, OUTPUT_DIR, RANDOM_STATE

STYLE_FEATURES: list[str] = [
    "Indice_Possession",
    "Indice_Verticalite",
    "Indice_Pressing_Haut",
]

# Mapping vérifié (KMeans K=5, n_init=50, random_state=42)
TEAM_STYLE_METADATA: dict[int, dict[str, object]] = {
    1: {
        "order": 0,
        "name": "Domination Totale (Possession & Pressing Haut)",
        "short": "Possession & Pressing",
        "color": "#0ea5e9",
        "description": "Contrôle territorial maximal : très haut volume de passes précises, jeu court et récupération agressive dans le tiers offensif.",
    },
    4: {
        "order": 1,
        "name": "Contrôle Patient & Bloc Médian",
        "short": "Contrôle Patient",
        "color": "#10b981",
        "description": "Jeu placé et sécurisé avec faible verticalité, privilégiant la patience en possession et un bloc médian organisé.",
    },
    2: {
        "order": 2,
        "name": "Gegenpressing & Transitions Directes",
        "short": "Pressing & Transitions",
        "color": "#f59e0b",
        "description": "Intensité défensive élevée dans le camp adverse suivie de projections rapides et verticales vers la surface.",
    },
    0: {
        "order": 3,
        "name": "Bloc Bas Compact & Attentiste",
        "short": "Bloc Bas Compact",
        "color": "#8b5cf6",
        "description": "Défense regroupée bas avec très faible pressing haut, cherchant à fermer les espaces avant de ressortir proprement.",
    },
    3: {
        "order": 4,
        "name": "Jeu Direct & Transitions Longues",
        "short": "Jeu Direct / Long",
        "color": "#ef4444",
        "description": "Verticalité maximale : forte proportion de passes longues, centres et duels aériens avec faible temps de possession.",
    },
}

TRAJECTORY_CLUBS: list[str] = [
    "Manchester City",
    "Arsenal",
    "Liverpool",
    "Real Madrid",
    "Barcelona",
    "Leverkusen",
    "Atlético Madrid",
    "Paris S-G",
    "Bayern Munich",
    "Inter",
]


def verify_team_style_mapping(centroids_df: pd.DataFrame) -> None:
    """Assertions métier garantissant la cohérence exacte des 5 philosophies d'équipes."""
    assert centroids_df["Indice_Possession"].idxmax() == 1, "C1 doit être Possession & Pressing (max Possession)"
    assert centroids_df["Indice_Pressing_Haut"].idxmax() == 1, "C1 doit avoir le max Pressing Haut"
    assert centroids_df["Indice_Verticalite"].idxmax() == 3, "C3 doit être Jeu Direct (max Verticalité)"
    assert centroids_df["Indice_Pressing_Haut"].idxmin() == 0, "C0 doit être Bloc Bas (min Pressing Haut)"


def plot_kmeans_selection(k_grid_df: pd.DataFrame, df_teams: pd.DataFrame, k_opt: int, out_path) -> None:
    """Figure 9 : Coude (Inertie), Silhouette & Davies-Bouldin (K=2..8) + profils moyens par ligue."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=300)

    # Panneau 1 : Coude Inertie + Silhouette + Davies-Bouldin
    ax1_r = ax1.twinx()
    l1 = ax1.plot(k_grid_df["k"], k_grid_df["inertia"], color="#0ea5e9", marker="o", linewidth=2.3, label="Inertie / WCSS (↓)")
    l2 = ax1_r.plot(k_grid_df["k"], k_grid_df["davies_bouldin"], color="#ef4444", marker="s", linestyle="--", linewidth=2.0, label="Davies-Bouldin (↓ meilleur)")
    l3 = ax1_r.plot(k_grid_df["k"], k_grid_df["silhouette"], color="#10b981", marker="^", linestyle="-.", linewidth=2.0, label="Silhouette (↑ meilleur)")
    ax1.axvline(k_opt, color="#0f172a", linestyle=":", linewidth=1.6)
    ax1.annotate(
        f"Optimum retenu\nK* = {k_opt}\n(Min local DB = {k_grid_df.loc[k_grid_df['k']==k_opt, 'davies_bouldin'].iloc[0]:.3f})",
        xy=(k_opt, k_grid_df.loc[k_grid_df["k"] == k_opt, "inertia"].iloc[0]),
        xytext=(k_opt + 0.65, 1180),
        arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.3),
        fontsize=9.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#0f172a", lw=0.8),
    )
    ax1.set_title("Sélection du nombre de philosophies d'équipes (K-Means)", fontweight="bold", pad=10)
    ax1.set_xlabel("Nombre de styles (K)")
    ax1.set_ylabel("Inertie intra-classe (WCSS)", color="#0284c7", fontweight="bold")
    ax1_r.set_ylabel("Silhouette / Davies-Bouldin", color="#334155")
    ax1.set_xticks(range(2, 9))
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", bbox_to_anchor=(0.98, 0.48), fontsize=8.6, frameon=True)

    # Panneau 2 : Signatures tactiques moyennes des 5 grands championnats (2017-2025)
    league_means = df_teams.groupby("Comp")[STYLE_FEATURES].mean()
    league_short = {
        "ENG-Premier League": "Premier League",
        "ESP-La Liga": "La Liga",
        "FRA-Ligue 1": "Ligue 1",
        "GER-Bundesliga": "Bundesliga",
        "ITA-Serie A": "Serie A",
    }
    league_means.index = [league_short.get(c, c) for c in league_means.index]
    x = np.arange(len(league_means))
    w = 0.25
    ax2.bar(x - w, league_means["Indice_Possession"], w, color="#0ea5e9", edgecolor="#0f172a", lw=0.5, label="Possession")
    ax2.bar(x, league_means["Indice_Pressing_Haut"], w, color="#10b981", edgecolor="#0f172a", lw=0.5, label="Pressing Haut")
    ax2.bar(x + w, league_means["Indice_Verticalite"], w, color="#f97316", edgecolor="#0f172a", lw=0.5, label="Verticalité (Jeu Direct)")
    ax2.axhline(0, color="#0f172a", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(league_means.index, fontweight="bold")
    ax2.set_ylabel("Indice tactique moyen (Z-score)")
    ax2.set_title("ADN Tactique moyen par championnat (Top 5 Européen, 2017–2025)", fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_styles_and_trajectories(df_teams: pd.DataFrame, out_path) -> None:
    """Figure 10 : Cartographie des 5 styles d'équipes + Trajectoires 2017-2025 de 4 clubs clés."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.6), dpi=300)

    ordered_sids = sorted(TEAM_STYLE_METADATA.keys(), key=lambda s: TEAM_STYLE_METADATA[s]["order"])
    for sid in ordered_sids:
        meta = TEAM_STYLE_METADATA[sid]
        sub = df_teams[df_teams["Style_ID"] == sid]
        ax1.scatter(
            sub["Indice_Possession"],
            sub["Indice_Pressing_Haut"],
            c=meta["color"],
            label=f"{meta['short']} (n={len(sub)})",
            alpha=0.65,
            s=36,
            edgecolors="white",
            linewidth=0.35,
        )
        cx, cy = float(sub["Indice_Possession"].mean()), float(sub["Indice_Pressing_Haut"].mean())
        ax1.scatter(cx, cy, c=meta["color"], s=170, marker="D", edgecolors="#0f172a", linewidth=1.4, zorder=6)

    ax1.axhline(0, color="#475569", linestyle="--", linewidth=0.9)
    ax1.axvline(0, color="#475569", linestyle="--", linewidth=0.9)
    ax1.set_title("Cartographie des 780 équipes-saisons (Possession × Pressing Haut)", fontweight="bold")
    ax1.set_xlabel("Indice de Possession (Z-score)")
    ax1.set_ylabel("Indice de Pressing Haut (Z-score)")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.4)

    # Panneau 2 : Trajectoires temporelles 2017-2025 de 4 transformations emblématiques
    ax2.scatter(
        df_teams["Indice_Possession"],
        df_teams["Indice_Pressing_Haut"],
        c="#cbd5e1",
        alpha=0.45,
        s=22,
        edgecolors="none",
    )
    featured_clubs = [
        ("Arsenal", "#ef4444", "o"),
        ("Leverkusen", "#10b981", "s"),
        ("Paris S-G", "#0ea5e9", "^"),
        ("Atlético Madrid", "#8b5cf6", "D"),
    ]
    for club, col, mk in featured_clubs:
        sub = df_teams[df_teams["Squad"] == club].sort_values("Season")
        xs = sub["Indice_Possession"].to_numpy()
        ys = sub["Indice_Pressing_Haut"].to_numpy()
        ax2.plot(xs, ys, color=col, linewidth=2.3, marker=mk, markersize=6, label=club, alpha=0.92, zorder=5)
        # Flèche sur la dernière saison + annotation début/fin
        if len(xs) >= 2:
            ax2.annotate(
                "",
                xy=(xs[-1], ys[-1]),
                xytext=(xs[-2], ys[-2]),
                arrowprops=dict(arrowstyle="->", color=col, lw=2.2),
                zorder=6,
            )
            ax2.text(xs[0] - 0.08, ys[0] - 0.16, f"{club[:3]} 17-18", fontsize=7.6, color=col, fontweight="bold", ha="center")
            ax2.text(
                xs[-1] + 0.06,
                ys[-1] + 0.12,
                f"{club} 24-25",
                fontsize=8.0,
                color=col,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col, alpha=0.88, lw=0.8),
                zorder=7,
            )

    ax2.axhline(0, color="#475569", linestyle="--", linewidth=0.9)
    ax2.axvline(0, color="#475569", linestyle="--", linewidth=0.9)
    ax2.set_title("Trajectoires tactiques emblématiques (2017-18 → 2024-25)", fontweight="bold")
    ax2.set_xlabel("Indice de Possession (Z-score)")
    ax2.set_ylabel("Indice de Pressing Haut (Z-score)")
    ax2.legend(loc="lower right", frameon=True, fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_style_role_bridge(lift_df: pd.DataFrame, share_df: pd.DataFrame, out_path) -> None:
    """Figure 11 : Pont Axe 1 <-> Axe 2 — Sur-représentation (Lift) des 9 rôles GMM par style d'équipe."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, ax = plt.subplots(figsize=(14, 5.6), dpi=300)

    # Annotations combinées : "23.4%\n(×1.56)"
    annot_labels = np.empty(lift_df.shape, dtype=object)
    for i in range(lift_df.shape[0]):
        for j in range(lift_df.shape[1]):
            annot_labels[i, j] = f"{share_df.iloc[i, j]:.1f}%\n(×{lift_df.iloc[i, j]:.2f})"

    sns.heatmap(
        lift_df,
        annot=annot_labels,
        fmt="",
        cmap="RdBu_r",
        center=1.0,
        vmin=0.35,
        vmax=2.15,
        linewidths=0.6,
        linecolor="#e2e8f0",
        ax=ax,
        cbar_kws={"label": "Indice de sur-représentation (Lift : 1,0 = moyenne européenne)"},
        annot_kws={"size": 8.0, "weight": "bold"},
    )
    ax.set_title(
        "Pont Micro ↔ Macro : Part (%) et Sur-représentation (Lift) des 9 rôles joueurs selon la philosophie d'équipe",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Rôle Tactique GMM (Axe 1)")
    ax.set_ylabel("Philosophie d'Équipe K-Means (Axe 2)")
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_phase5a() -> None:
    """Exécute la Phase 5A complète : K-Means équipes, trajectoires 2017-2025, pont rôles, exports."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df_teams = pd.read_csv(OUTPUT_DIR / "teams_prepared.csv")
    df_players = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
    gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
    role_meta = gmm_art["role_metadata"]

    X = df_teams[STYLE_FEATURES].to_numpy(dtype=float)

    # 1. Grille K-Means pour K in [2, 8]
    k_grid_rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE)
        lbls = km.fit_predict(X)
        k_grid_rows.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(float(silhouette_score(X, lbls)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X, lbls)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X, lbls)), 1),
            }
        )
    k_grid_df = pd.DataFrame(k_grid_rows)

    # 2. Modèle K-Means optimal retenu : K* = 5
    k_opt = 5
    km_final = KMeans(n_clusters=k_opt, n_init=50, random_state=RANDOM_STATE)
    style_ids = km_final.fit_predict(X)

    df_teams["Style_ID"] = style_ids
    centroids_df = df_teams.groupby("Style_ID")[STYLE_FEATURES].mean()
    verify_team_style_mapping(centroids_df)

    df_teams["Style_Name"] = [TEAM_STYLE_METADATA[s]["name"] for s in style_ids]
    df_teams["Style_Short"] = [TEAM_STYLE_METADATA[s]["short"] for s in style_ids]
    df_teams["Style_Color"] = [TEAM_STYLE_METADATA[s]["color"] for s in style_ids]

    # Distance au centroïde de son style (mesure de pureté stylistique de l'équipe)
    dists_to_center = np.linalg.norm(X - km_final.cluster_centers_[style_ids], axis=1)
    df_teams["Style_Centroid_Dist"] = np.round(dists_to_center, 4)

    # 3. Pont Axe 1 <-> Axe 2 : Composition en rôles GMM par philosophie d'équipe
    merged = df_players.merge(
        df_teams[["Squad", "Comp", "Season", "Style_ID", "Style_Short"]],
        on=["Squad", "Comp", "Season"],
        how="inner",
    )
    ordered_sids = sorted(TEAM_STYLE_METADATA.keys(), key=lambda s: TEAM_STYLE_METADATA[s]["order"])
    ordered_cids = sorted(role_meta.keys(), key=lambda c: role_meta[c]["order"])
    style_labels_ord = [TEAM_STYLE_METADATA[s]["short"] for s in ordered_sids]
    role_labels_ord = [role_meta[c]["short"] for c in ordered_cids]

    # Pondération par minutes jouées pour refléter le temps de jeu réel de chaque rôle dans le style
    ct_min = pd.pivot_table(
        merged,
        values="Min",
        index="Style_Short",
        columns="Role_Short",
        aggfunc="sum",
        fill_value=0.0,
    ).reindex(index=style_labels_ord, columns=role_labels_ord)

    share_df = ct_min.div(ct_min.sum(axis=1), axis=0) * 100.0
    global_share = (ct_min.sum(axis=0) / ct_min.values.sum()) * 100.0
    lift_df = share_df.div(global_share, axis=1)

    # 4. Trajectoires temporelles 2017-2025 des grands clubs
    trajectories = {}
    for club in TRAJECTORY_CLUBS:
        sub = df_teams[df_teams["Squad"] == club].sort_values("Season")
        if len(sub) > 0:
            trajectories[club] = [
                {
                    "season": int(r["Season"]),
                    "season_label": r["Season_Label"],
                    "comp": r["Comp"],
                    "possession": round(float(r["Indice_Possession"]), 3),
                    "verticalite": round(float(r["Indice_Verticalite"]), 3),
                    "pressing_haut": round(float(r["Indice_Pressing_Haut"]), 3),
                    "possession_100": round(float(r["Indice_Possession_100"]), 1),
                    "verticalite_100": round(float(r["Indice_Verticalite_100"]), 1),
                    "pressing_haut_100": round(float(r["Indice_Pressing_Haut_100"]), 1),
                    "style_id": int(r["Style_ID"]),
                    "style_short": r["Style_Short"],
                }
                for _, r in sub.iterrows()
            ]

    # Résumé de chaque philosophie
    style_summaries = []
    for sid in ordered_sids:
        meta = TEAM_STYLE_METADATA[sid]
        sub = df_teams[df_teams["Style_ID"] == sid]
        ex_clubs = (
            sub.sort_values("Style_Centroid_Dist")
            .head(5)
            .apply(lambda r: f"{r['Squad']} ({r['Season_Label']})", axis=1)
            .tolist()
        )
        style_summaries.append(
            {
                "style_id": int(sid),
                "order": int(meta["order"]),
                "name": meta["name"],
                "short": meta["short"],
                "color": meta["color"],
                "description": meta["description"],
                "count": int(len(sub)),
                "share_pct": round(float(len(sub) / len(df_teams) * 100.0), 2),
                "mean_possession": round(float(sub["Indice_Possession"].mean()), 3),
                "mean_verticalite": round(float(sub["Indice_Verticalite"].mean()), 3),
                "mean_pressing_haut": round(float(sub["Indice_Pressing_Haut"].mean()), 3),
                "mean_npxg_p90": round(float(sub["Expected_npxG_p90"].mean()), 3),
                "exemplars": ex_clubs,
                "top_overrepresented_roles": {
                    k: round(float(v), 2)
                    for k, v in lift_df.loc[meta["short"]].nlargest(3).items()
                },
            }
        )

    # 5. Sauvegardes propres
    joblib.dump(
        {
            "kmeans": km_final,
            "k_opt": k_opt,
            "style_features": STYLE_FEATURES,
            "style_metadata": TEAM_STYLE_METADATA,
            "role_share_by_style_pct": share_df.round(2).to_dict(orient="index"),
            "role_lift_by_style": lift_df.round(3).to_dict(orient="index"),
        },
        MODELS_DIR / "kmeans_team_styles.joblib",
    )

    df_teams.to_csv(OUTPUT_DIR / "teams_clustered.csv", index=False)

    summary_payload = {
        "n_teams_seasons": int(len(df_teams)),
        "k_opt": k_opt,
        "indices_correlation": df_teams[STYLE_FEATURES].corr().round(4).to_dict(),
        "kmeans_grid": k_grid_rows,
        "styles": style_summaries,
        "league_means": df_teams.groupby("Comp")[STYLE_FEATURES].mean().round(3).to_dict(orient="index"),
        "role_share_by_style_pct": share_df.round(2).to_dict(orient="index"),
        "role_lift_by_style": lift_df.round(3).to_dict(orient="index"),
        "trajectories": trajectories,
    }
    with open(OUTPUT_DIR / "team_styles_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    # Figures 300 DPI
    plot_kmeans_selection(k_grid_df, df_teams, k_opt, FIGURES_DIR / "fig09_team_kmeans_selection.png")
    plot_styles_and_trajectories(df_teams, FIGURES_DIR / "fig10_team_styles_trajectories.png")
    plot_style_role_bridge(lift_df, share_df, FIGURES_DIR / "fig11_team_style_role_matrix.png")

    print("=== PHASE 5A (MACRO-ANALYSE DES STYLES D'ÉQUIPES) TERMINÉE ===")
    print(f"Équipes-saisons segmentées : {len(df_teams)} | Optimum K-Means : K* = {k_opt}")
    sel_k = k_grid_df[k_grid_df["k"] == k_opt].iloc[0]
    print(f"Inertie = {sel_k['inertia']:.1f} | Silhouette = {sel_k['silhouette']:.4f} | Davies-Bouldin = {sel_k['davies_bouldin']:.4f} | CH = {sel_k['calinski_harabasz']:.1f}")

    print("\n--- Les 5 Philosophies de Jeu découvertes ---")
    for st in style_summaries:
        print(
            f"  [S{st['style_id']}] {st['name']:46s} | n={st['count']:3d} ({st['share_pct']:4.1f}%) | "
            f"Pos={st['mean_possession']:+.2f}, Vert={st['mean_verticalite']:+.2f}, Press={st['mean_pressing_haut']:+.2f}"
        )
        print(f"       Rôles sur-représentés (Lift) : {st['top_overrepresented_roles']}")

    print("\n--- Exemple de transformations tactiques 2017-18 -> 2024-25 ---")
    for club in ("Arsenal", "Leverkusen", "Paris S-G", "Manchester City", "Atlético Madrid"):
        tr = trajectories.get(club, [])
        if len(tr) >= 2:
            t0, t1 = tr[0], tr[-1]
            print(
                f"  {club:16s} : {t0['season_label']} [{t0['style_short']:22s} | Pos={t0['possession']:+.2f}, Press={t0['pressing_haut']:+.2f}]"
                f"  -->  {t1['season_label']} [{t1['style_short']:22s} | Pos={t1['possession']:+.2f}, Press={t1['pressing_haut']:+.2f}]"
            )


if __name__ == "__main__":
    run_phase5a()
