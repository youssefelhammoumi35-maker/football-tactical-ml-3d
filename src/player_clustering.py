"""
src/player_clustering.py
Phase 3 : Clustering probabiliste des joueurs (GMM) & détection des profils hybrides
  - Recherche sur grille GMM : covariance_type in {full, tied, diag} x K in [4, 12]
  - Benchmark comparatif : GMM vs K-Means vs CAH Ward (BIC, AIC, Silhouette, DB, CH, ARI)
  - Sélection justifiée du modèle optimal : GMM full, K = 9 (coude BIC majeur -319 de K=8 à K=9)
  - Labellisation métier vérifiée des 9 rôles tactiques (du défenseur stoppeur au buteur)
  - Calcul des probabilités a posteriori, entropie de Shannon normalisée et détection hybride
  - Extraction d'études de cas réelles (joueurs purs & hybrides emblématiques)
  - Sauvegarde modèle (models/gmm_player_roles.joblib) + figures 300 DPI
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
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
    TACTICAL_FEATURES,
)

# Seuils explicites et transparents pour définir un profil tactique hybride
HYBRID_MAX_P1: float = 0.75
HYBRID_MIN_P2: float = 0.20

# Mapping vérifié (GMM full, K=9, n_init=5, reg_covar=1e-5, random_state=42)
# Ordonné tactiquement de la défense vers l'attaque pour les visualisations
ROLE_METADATA: dict[int, dict[str, object]] = {
    1: {
        "order": 0,
        "name": "Défenseur Central Stoppeur",
        "short": "DC Stoppeur",
        "line": "Défense",
        "color": "#1d4ed8",
        "description": "Défenseur axial de bloc bas/médian, dominant dans les dégagements, duels aériens et tacles en surface.",
    },
    8: {
        "order": 1,
        "name": "Défenseur Central Relanceur",
        "short": "DC Relanceur",
        "line": "Défense",
        "color": "#0284c7",
        "description": "Défenseur central premier relanceur à fort volume de passes, sorties de balle et orientation longue.",
    },
    0: {
        "order": 2,
        "name": "Latéral Défensif & Couloir",
        "short": "Latéral Défensif",
        "line": "Défense",
        "color": "#06b6d4",
        "description": "Défenseur de couloir équilibré combinant tacles dans le tiers défensif, interceptions et centres.",
    },
    7: {
        "order": 3,
        "name": "Meneur / Créateur Avancé (N°10 & Piston)",
        "short": "Meneur / Créateur",
        "line": "Création",
        "color": "#14b8a6",
        "description": "Créateur de demi-espace ou piston ultra-offensif à très haut volume de passes surface (PPA), centres, xAG et SCA (De Bruyne, Ødegaard, Hakimi, Alexander-Arnold).",
    },
    4: {
        "order": 4,
        "name": "Sentinelle / Récupérateur",
        "short": "Sentinelle",
        "line": "Milieu",
        "color": "#10b981",
        "description": "Milieu d'impact et d'équilibre axé sur les tacles en zone médiane, récupérations et sécurité de passe.",
    },
    5: {
        "order": 5,
        "name": "Métronome / Regista",
        "short": "Métronome",
        "line": "Milieu",
        "color": "#84cc16",
        "description": "Organisateur profond dictant le tempo par ses passes progressives, passes dernier tiers et renversements.",
    },
    6: {
        "order": 6,
        "name": "Milieu Offensif / Ailier de Liaison",
        "short": "Ailier / MO Liaison",
        "line": "Attaque",
        "color": "#f59e0b",
        "description": "Joueur offensif mobile reliant le milieu et l'attaque par ses conduites, dribbles et réceptions progressives.",
    },
    3: {
        "order": 7,
        "name": "Ailier Percutant / Créateur Élite",
        "short": "Ailier Percutant",
        "line": "Attaque",
        "color": "#f97316",
        "description": "Détonateur offensif d'élite cumulant conduites dans la surface, dribbles, réceptions et création décisive.",
    },
    2: {
        "order": 8,
        "name": "Buteur / Pivot de Surface",
        "short": "Buteur / Pivot",
        "line": "Attaque",
        "color": "#ef4444",
        "description": "Avant-centre finisseur focalisé sur les npxG, touches dans la surface adverse, volume de tirs et jeu aérien.",
    },
}

RADAR_FEATURES: list[tuple[str, str]] = [
    ("Expected_npxG_p90", "Finition\n(npxG)"),
    ("SCA_SCA_p90", "Création\n(SCA)"),
    ("Progression_PrgC_p90", "Percussion\n(PrgC)"),
    ("Progression_PrgP_p90", "Progression\n(PrgP)"),
    ("Total_Cmp_p90", "Volume\nPasses"),
    ("Pass Types_Crs_p90", "Couloir\n(Centres)"),
    ("Tkl_Mid 3rd_p90", "Pressing\nMédian"),
    ("Clr__p90", "Défense\nBasse (Clr)"),
]


def compute_normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Calcule l'entropie de Shannon normalisée dans [0, 1] pour chaque joueur."""
    p = np.clip(probs, 1e-12, 1.0)
    k = probs.shape[1]
    return -np.sum(p * np.log(p), axis=1) / np.log(k)


def verify_role_mapping(z_means: pd.DataFrame) -> None:
    """Assertions métier garantissant la cohérence exacte de la labellisation des clusters."""
    assert z_means["Clr__p90"].idxmax() == 1, "Cluster 1 doit être DC Stoppeur (max Clr)"
    assert z_means["Expected_npxG_p90"].idxmax() == 2, "Cluster 2 doit être Buteur (max npxG)"
    assert z_means["Carries_CPA_p90"].idxmax() == 3, "Cluster 3 doit être Ailier Percutant (max Carries_CPA)"
    assert z_means["Tkl_Mid 3rd_p90"].idxmax() == 4, "Cluster 4 doit être Sentinelle (max Tkl_Mid)"
    assert z_means["1/3__p90"].idxmax() == 5, "Cluster 5 doit être Métronome (max 1/3)"
    assert z_means["PPA__p90"].idxmax() == 7, "Cluster 7 doit être Piston Créateur (max PPA)"


def plot_bic_and_algo_benchmark(
    gmm_grid_df: pd.DataFrame,
    algo_df: pd.DataFrame,
    k_opt: int,
    out_path,
) -> None:
    """Figure 4 : Courbes BIC/AIC de la grille GMM + comparaison GMM vs K-Means vs CAH Ward."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=300)

    # Sous-graphique 1 : BIC par type de covariance
    cov_styles = {
        "full": ("#0ea5e9", "o", "-", "GMM Full (covariance libre)"),
        "diag": ("#f59e0b", "s", "--", "GMM Diag (covariance diagonale)"),
        "tied": ("#8b5cf6", "^", "-.", "GMM Tied (covariance partagée)"),
    }
    for cov, (col, mk, ls, lbl) in cov_styles.items():
        sub = gmm_grid_df[gmm_grid_df["covariance_type"] == cov].sort_values("k")
        ax1.plot(sub["k"], sub["bic"] / 1000.0, color=col, marker=mk, linestyle=ls, linewidth=2.2, markersize=6, label=lbl)

    bic_opt = float(
        gmm_grid_df[(gmm_grid_df["covariance_type"] == "full") & (gmm_grid_df["k"] == k_opt)]["bic"].iloc[0]
    ) / 1000.0
    ax1.axvline(k_opt, color="#ef4444", linestyle=":", linewidth=1.6)
    ax1.annotate(
        f"Modèle retenu\nGMM Full (K={k_opt})\nBIC = {bic_opt:.1f}k",
        xy=(k_opt, bic_opt),
        xytext=(k_opt - 2.6, bic_opt + 6.5),
        arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.4),
        fontsize=9.2,
        fontweight="bold",
        color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.32", fc="#fef2f2", ec="#ef4444", lw=0.8),
    )
    ax1.set_title("Sélection de modèle GMM : Critère BIC (plus bas = meilleur)", fontweight="bold", pad=10)
    ax1.set_xlabel("Nombre de rôles (K)")
    ax1.set_ylabel("BIC (en milliers)")
    ax1.set_xticks(range(4, 13))
    ax1.legend(loc="upper right", frameon=True, fontsize=9)

    # Sous-graphique 2 : Comparaison Silhouette & Davies-Bouldin (GMM Full vs K-Means vs CAH Ward)
    algo_styles = {
        "GMM_full": ("#0ea5e9", "o", "-", "GMM (full)"),
        "KMeans": ("#10b981", "s", "--", "K-Means"),
        "CAH_Ward": ("#f97316", "^", "-.", "CAH (Ward)"),
    }
    ax2_twin = ax2.twinx()
    for algo, (col, mk, ls, lbl) in algo_styles.items():
        sub = algo_df[algo_df["algorithm"] == algo].sort_values("k")
        ax2.plot(sub["k"], sub["silhouette"], color=col, marker=mk, linestyle=ls, linewidth=2.2, markersize=6, label=f"{lbl} — Silhouette (↑)")
        ax2_twin.plot(sub["k"], sub["davies_bouldin"], color=col, marker=mk, linestyle=":", linewidth=1.3, markersize=4, alpha=0.55)

    ax2.axvline(k_opt, color="#ef4444", linestyle=":", linewidth=1.5)
    ax2.set_title("Benchmark comparatif : Silhouette (traits pleins) & Davies-Bouldin (pointillés)", fontweight="bold", pad=10)
    ax2.set_xlabel("Nombre de clusters (K)")
    ax2.set_ylabel("Score de Silhouette (↑ meilleur)", fontweight="bold")
    ax2_twin.set_ylabel("Indice de Davies-Bouldin (↓ meilleur)", color="#475569")
    ax2.set_xticks(range(4, 13))
    ax2.legend(loc="upper right", frameon=True, fontsize=8.8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roles_and_hybrids(df_out: pd.DataFrame, out_path) -> None:
    """Figure 5 : Cartographie des 9 rôles GMM (PC1 x PC2) + zone d'hybridité (entropie)."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.6), dpi=300)

    ordered_cids = sorted(ROLE_METADATA.keys(), key=lambda c: ROLE_METADATA[c]["order"])
    for cid in ordered_cids:
        meta = ROLE_METADATA[cid]
        sub = df_out[df_out["Cluster_ID"] == cid]
        ax1.scatter(
            sub["PC1"],
            sub["PC2"],
            c=meta["color"],
            label=f"{meta['short']} (n={len(sub)})",
            alpha=0.35,
            s=12,
            edgecolors="none",
        )
        cx, cy = float(sub["PC1"].mean()), float(sub["PC2"].mean())
        ax1.scatter(cx, cy, c=meta["color"], s=110, edgecolors="#0f172a", linewidth=1.3, zorder=6)
        label_offsets = {
            4: (-0.35, -0.78),   # Sentinelle en dessous pour éviter Latéral Défensif
            0: (0.28, 0.72),     # Latéral Défensif au-dessus
            8: (-0.45, 0.72),    # DC Relanceur légèrement décalé à gauche
        }
        dx, dy = label_offsets.get(cid, (0.0, 0.52))
        ax1.text(
            cx + dx,
            cy + dy,
            meta["short"],
            fontsize=8.0,
            fontweight="bold",
            ha="center",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=meta["color"], alpha=0.90, lw=0.9),
            zorder=7,
        )

    ax1.axhline(0, color="#64748b", linestyle="--", linewidth=0.8)
    ax1.axvline(0, color="#64748b", linestyle="--", linewidth=0.8)
    ax1.set_title("9 Rôles Tactiques découverts par GMM (plan PC1 × PC2)", fontweight="bold")
    ax1.set_xlabel("PC1 (36,1 %) : Défense basse ↔ Présence offensive")
    ax1.set_ylabel("PC2 (17,6 %) : Finisseur/Duel ↔ Organisateur")
    leg = ax1.legend(loc="lower left", fontsize=7.8, ncol=2, frameon=True, markerscale=2.0)
    for lh in leg.legend_handles:
        lh.set_alpha(0.95)

    # Sous-graphique 2 : Carte de l'hybridité (Entropie de Shannon normalisée)
    sc = ax2.scatter(
        df_out["PC1"],
        df_out["PC2"],
        c=df_out["Entropy_Norm"],
        cmap="magma",
        alpha=0.45,
        s=12,
        vmin=0.0,
        vmax=0.65,
        edgecolors="none",
    )
    cbar = plt.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label("Entropie normalisée (0 = rôle pur, ↑ = profil hybride)", fontsize=9.5)
    n_hyb = int(df_out["Is_Hybrid"].sum())
    pct_hyb = float(df_out["Is_Hybrid"].mean() * 100.0)
    ax2.set_title(
        f"Frontières tactiques & Profils Hybrides (n = {n_hyb} joueurs, {pct_hyb:.1f} %)",
        fontweight="bold",
    )
    ax2.set_xlabel("PC1 (36,1 %) : Défense basse ↔ Présence offensive")
    ax2.set_ylabel("PC2 (17,6 %) : Finisseur/Duel ↔ Organisateur")
    ax2.axhline(0, color="#64748b", linestyle="--", linewidth=0.8)
    ax2.axvline(0, color="#64748b", linestyle="--", linewidth=0.8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roles_radars(z_means: pd.DataFrame, out_path) -> None:
    """Figure 6 : Grille 3x3 de Radar Charts comparant l'ADN tactique (Z-scores) des 9 rôles."""
    ordered_cids = sorted(ROLE_METADATA.keys(), key=lambda c: ROLE_METADATA[c]["order"])
    feats = [f for f, _ in RADAR_FEATURES]
    labels = [lbl for _, lbl in RADAR_FEATURES]
    n_vars = len(feats)
    angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, axes = plt.subplots(3, 3, figsize=(15.5, 14.2), subplot_kw=dict(polar=True), dpi=300)
    axes_flat = axes.ravel()

    for idx, cid in enumerate(ordered_cids):
        ax = axes_flat[idx]
        meta = ROLE_METADATA[cid]
        vals = np.clip(z_means.loc[cid, feats].to_numpy(dtype=float), -1.5, 2.2).tolist()
        vals += vals[:1]
        zero_ring = [0.0] * (n_vars + 1)

        ax.plot(angles, zero_ring, color="#94a3b8", linestyle="--", linewidth=0.9)
        ax.plot(angles, vals, color=meta["color"], linewidth=2.3)
        ax.fill(angles, vals, color=meta["color"], alpha=0.25)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=8.3, fontweight="bold", color="#1e293b")
        ax.set_ylim(-1.5, 2.2)
        ax.set_yticks([-1.0, 0.0, 1.0, 2.0])
        ax.set_yticklabels(["-1σ", "0", "+1σ", "+2σ"], fontsize=7.2, color="#64748b")
        ax.set_title(
            f"{meta['name']}\n({meta['line']})",
            fontsize=10.2,
            fontweight="bold",
            color=meta["color"],
            pad=14,
        )

    plt.suptitle(
        "Empreinte Tactique (Z-Scores moyens) des 9 Rôles découverts par GMM",
        fontsize=14.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_phase3() -> None:
    """Exécute la Phase 3 complète : grille GMM, benchmark, profils hybrides, exports."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df_players = pd.read_csv(OUTPUT_DIR / "players_tactical.csv", low_memory=False)
    df_pca = pd.read_csv(OUTPUT_DIR / "players_pca.csv", low_memory=False)
    X_pca = np.load(OUTPUT_DIR / "X_pca.npy")
    X_scaled = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
    assert len(df_players) == X_pca.shape[0] == X_scaled.shape[0]

    # 1. Recherche sur grille GMM (3 covariances x 9 valeurs de K = 27 modèles)
    gmm_grid_rows = []
    for cov in ("full", "tied", "diag"):
        for k in range(4, 13):
            model = GaussianMixture(
                n_components=k,
                covariance_type=cov,
                n_init=5,
                max_iter=300,
                reg_covar=1e-5,
                random_state=RANDOM_STATE,
            )
            lbls = model.fit_predict(X_pca)
            probs = model.predict_proba(X_pca)
            sp = np.sort(probs, axis=1)
            hyb_rate = float(((sp[:, -1] < HYBRID_MAX_P1) & (sp[:, -2] >= HYBRID_MIN_P2)).mean() * 100.0)
            gmm_grid_rows.append(
                {
                    "covariance_type": cov,
                    "k": k,
                    "bic": round(float(model.bic(X_pca)), 2),
                    "aic": round(float(model.aic(X_pca)), 2),
                    "log_likelihood": round(float(model.score(X_pca)), 4),
                    "silhouette": round(
                        float(silhouette_score(X_pca, lbls, sample_size=4000, random_state=RANDOM_STATE)), 4
                    ),
                    "davies_bouldin": round(float(davies_bouldin_score(X_pca, lbls)), 4),
                    "calinski_harabasz": round(float(calinski_harabasz_score(X_pca, lbls)), 1),
                    "hybrid_pct": round(hyb_rate, 2),
                }
            )
    gmm_grid_df = pd.DataFrame(gmm_grid_rows)

    # 2. Benchmark comparatif GMM Full vs K-Means vs CAH Ward pour K in [4, 12]
    algo_rows = []
    labels_at_kopt: dict[str, np.ndarray] = {}
    k_opt = 9
    # Dendrogramme Ward calculé une seule fois (mathématiquement identique à AgglomerativeClustering)
    ward_linkage = linkage(X_pca, method="ward")

    for k in range(4, 13):
        # GMM full (reprend de la grille)
        g_row = gmm_grid_df[(gmm_grid_df["covariance_type"] == "full") & (gmm_grid_df["k"] == k)].iloc[0]
        algo_rows.append(
            {
                "algorithm": "GMM_full",
                "k": k,
                "silhouette": float(g_row["silhouette"]),
                "davies_bouldin": float(g_row["davies_bouldin"]),
                "calinski_harabasz": float(g_row["calinski_harabasz"]),
            }
        )
        # K-Means
        km_lbls = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit_predict(X_pca)
        algo_rows.append(
            {
                "algorithm": "KMeans",
                "k": k,
                "silhouette": round(
                    float(silhouette_score(X_pca, km_lbls, sample_size=4000, random_state=RANDOM_STATE)), 4
                ),
                "davies_bouldin": round(float(davies_bouldin_score(X_pca, km_lbls)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_pca, km_lbls)), 1),
            }
        )
        # CAH Ward (découpe du dendrogramme à K clusters)
        ward_lbls = fcluster(ward_linkage, t=k, criterion="maxclust") - 1
        algo_rows.append(
            {
                "algorithm": "CAH_Ward",
                "k": k,
                "silhouette": round(
                    float(silhouette_score(X_pca, ward_lbls, sample_size=4000, random_state=RANDOM_STATE)), 4
                ),
                "davies_bouldin": round(float(davies_bouldin_score(X_pca, ward_lbls)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_pca, ward_lbls)), 1),
            }
        )
        if k == k_opt:
            labels_at_kopt["KMeans"] = km_lbls
            labels_at_kopt["CAH_Ward"] = ward_lbls

    algo_df = pd.DataFrame(algo_rows)

    # 3. Entraînement du modèle GMM final retenu : full, K = 9
    gmm_final = GaussianMixture(
        n_components=k_opt,
        covariance_type="full",
        n_init=5,
        max_iter=300,
        reg_covar=1e-5,
        random_state=RANDOM_STATE,
    )
    cluster_ids = gmm_final.fit_predict(X_pca)
    probs = gmm_final.predict_proba(X_pca)
    labels_at_kopt["GMM_full"] = cluster_ids

    # Concordance inter-algorithmes (ARI) à K = 9
    ari_matrix = {
        "GMM_vs_KMeans": round(float(adjusted_rand_score(labels_at_kopt["GMM_full"], labels_at_kopt["KMeans"])), 4),
        "GMM_vs_CAH_Ward": round(float(adjusted_rand_score(labels_at_kopt["GMM_full"], labels_at_kopt["CAH_Ward"])), 4),
        "KMeans_vs_CAH_Ward": round(float(adjusted_rand_score(labels_at_kopt["KMeans"], labels_at_kopt["CAH_Ward"])), 4),
    }

    # Vérification métier de la correspondance des 9 clusters
    Z_df = pd.DataFrame(X_scaled, columns=TACTICAL_FEATURES)
    z_means = Z_df.groupby(cluster_ids).mean()
    raw_means = df_players[TACTICAL_FEATURES].groupby(cluster_ids).mean()
    verify_role_mapping(z_means)

    # 4. Extraction des probabilités, rôles primaires/secondaires et profils hybrides
    order_desc = np.argsort(-probs, axis=1)
    top1_id = order_desc[:, 0]
    top2_id = order_desc[:, 1]
    prob1 = probs[np.arange(len(probs)), top1_id]
    prob2 = probs[np.arange(len(probs)), top2_id]
    entropy_norm = compute_normalized_entropy(probs)
    is_hybrid = (prob1 < HYBRID_MAX_P1) & (prob2 >= HYBRID_MIN_P2)

    pc_cols = [f"PC{i + 1}" for i in range(X_pca.shape[1])]
    df_out = pd.concat(
        [
            df_players.reset_index(drop=True),
            df_pca[pc_cols].reset_index(drop=True),
        ],
        axis=1,
    )
    df_out["Cluster_ID"] = top1_id
    df_out["Role_Principal"] = [ROLE_METADATA[c]["name"] for c in top1_id]
    df_out["Role_Short"] = [ROLE_METADATA[c]["short"] for c in top1_id]
    df_out["Role_Line"] = [ROLE_METADATA[c]["line"] for c in top1_id]
    df_out["Prob_Principal"] = np.round(prob1, 4)
    df_out["Cluster_Secondaire_ID"] = top2_id
    df_out["Role_Secondaire"] = [ROLE_METADATA[c]["name"] for c in top2_id]
    df_out["Prob_Secondaire"] = np.round(prob2, 4)
    df_out["Entropy_Norm"] = np.round(entropy_norm, 4)
    df_out["Is_Hybrid"] = is_hybrid

    for cid in range(k_opt):
        df_out[f"Prob_C{cid}"] = np.round(probs[:, cid], 4)

    # Top paires hybrides les plus fréquentes
    hyb_df = df_out[df_out["Is_Hybrid"]].copy()
    hyb_df["Hybrid_Pair"] = hyb_df.apply(
        lambda r: " + ".join(sorted([ROLE_METADATA[r["Cluster_ID"]]["short"], ROLE_METADATA[r["Cluster_Secondaire_ID"]]["short"]])),
        axis=1,
    )
    top_hybrid_pairs = hyb_df["Hybrid_Pair"].value_counts().head(8).to_dict()

    # 5. Études de cas réelles (joueurs emblématiques purs et hybrides)
    case_queries = [
        # Profils purs emblématiques
        ("Lionel Messi", "Barcelona", 2021),
        ("Kylian Mbappé", "Real Madrid", 2425),
        ("Erling Haaland", "Manchester City", 2324),
        ("Mohamed Salah", "Liverpool", 2425),
        ("Vitinha", "Paris S-G", 2425),
        ("Martin Ødegaard", "Arsenal", 2324),
        ("Achraf Hakimi", "Paris S-G", 2425),
        ("Virgil van Dijk", "Liverpool", 2425),
        ("N'Golo Kanté", "Chelsea", 2021),
        # Profils hybrides emblématiques
        ("Rodri", "Manchester City", 2324),
        ("Antoine Griezmann", "Atlético Madrid", 2425),
        ("Bernardo Silva", "Manchester City", 2223),
        ("Joško Gvardiol", "Manchester City", 2324),
        ("Jurriën Timber", "Arsenal", 2425),
        ("Jules Koundé", "Barcelona", 2425),
        ("Pablo Barrios", "Atlético Madrid", 2425),
        ("Granit Xhaka", "Arsenal", 2223),
        ("Julián Álvarez", "Manchester City", 2324),
    ]
    case_studies = []
    for name, squad, sn in case_queries:
        sub = df_out[(df_out["Player"] == name) & (df_out["Squad"] == squad) & (df_out["Season"] == sn)]
        if len(sub) > 0:
            r = sub.iloc[0]
            case_studies.append(
                {
                    "player": r["Player"],
                    "squad": r["Squad"],
                    "season": r["Season_Label"],
                    "pos_fbref": r["Pos"],
                    "role_principal": r["Role_Principal"],
                    "prob_principal": round(float(r["Prob_Principal"] * 100.0), 1),
                    "role_secondaire": r["Role_Secondaire"],
                    "prob_secondaire": round(float(r["Prob_Secondaire"] * 100.0), 1),
                    "entropy_norm": round(float(r["Entropy_Norm"]), 3),
                    "is_hybrid": bool(r["Is_Hybrid"]),
                }
            )

    # Profils résumés par rôle
    ordered_cids = sorted(ROLE_METADATA.keys(), key=lambda c: ROLE_METADATA[c]["order"])
    role_summaries = []
    for cid in ordered_cids:
        mask = cluster_ids == cid
        meta = ROLE_METADATA[cid]
        z_s = z_means.loc[cid]
        role_summaries.append(
            {
                "cluster_id": int(cid),
                "order": int(meta["order"]),
                "name": meta["name"],
                "short": meta["short"],
                "line": meta["line"],
                "color": meta["color"],
                "description": meta["description"],
                "count": int(mask.sum()),
                "share_pct": round(float(mask.mean() * 100.0), 2),
                "hybrid_pct": round(float(df_out.loc[mask, "Is_Hybrid"].mean() * 100.0), 2),
                "mean_purity_pct": round(float(df_out.loc[mask, "Prob_Principal"].mean() * 100.0), 1),
                "top_pos_fbref": df_out.loc[mask, "Pos"].value_counts().head(3).to_dict(),
                "top_strengths_z": {k: round(float(v), 2) for k, v in z_s.nlargest(5).items()},
                "top_weaknesses_z": {k: round(float(v), 2) for k, v in z_s.nsmallest(3).items()},
                "radar_z": {f: round(float(z_s[f]), 3) for f, _ in RADAR_FEATURES},
            }
        )

    # 6. Sauvegardes propres (modèle, CSV, JSON, figures)
    joblib.dump(
        {
            "gmm": gmm_final,
            "k_opt": k_opt,
            "covariance_type": "full",
            "role_metadata": ROLE_METADATA,
            "hybrid_thresholds": {"max_p1": HYBRID_MAX_P1, "min_p2": HYBRID_MIN_P2},
            "radar_features": RADAR_FEATURES,
            "z_centroids": z_means.to_dict(orient="index"),
            "raw_centroids": raw_means.to_dict(orient="index"),
        },
        MODELS_DIR / "gmm_player_roles.joblib",
    )

    df_out.to_csv(OUTPUT_DIR / "players_clustered.csv", index=False)

    benchmark_payload = {
        "selected_model": {
            "algorithm": "GMM",
            "covariance_type": "full",
            "k_opt": k_opt,
            "bic": float(gmm_grid_df[(gmm_grid_df["covariance_type"] == "full") & (gmm_grid_df["k"] == k_opt)]["bic"].iloc[0]),
            "aic": float(gmm_grid_df[(gmm_grid_df["covariance_type"] == "full") & (gmm_grid_df["k"] == k_opt)]["aic"].iloc[0]),
            "silhouette": float(gmm_grid_df[(gmm_grid_df["covariance_type"] == "full") & (gmm_grid_df["k"] == k_opt)]["silhouette"].iloc[0]),
            "davies_bouldin": float(gmm_grid_df[(gmm_grid_df["covariance_type"] == "full") & (gmm_grid_df["k"] == k_opt)]["davies_bouldin"].iloc[0]),
            "calinski_harabasz": float(gmm_grid_df[(gmm_grid_df["covariance_type"] == "full") & (gmm_grid_df["k"] == k_opt)]["calinski_harabasz"].iloc[0]),
            "n_hybrids": int(is_hybrid.sum()),
            "hybrid_pct": round(float(is_hybrid.mean() * 100.0), 2),
            "mean_entropy_norm": round(float(entropy_norm.mean()), 4),
        },
        "ari_at_k9": ari_matrix,
        "gmm_grid": gmm_grid_rows,
        "algorithm_benchmark": algo_rows,
        "roles": role_summaries,
        "top_hybrid_pairs": top_hybrid_pairs,
        "case_studies": case_studies,
    }
    with open(OUTPUT_DIR / "clustering_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_payload, f, indent=2, ensure_ascii=False)

    # Figures 300 DPI
    plot_bic_and_algo_benchmark(gmm_grid_df, algo_df, k_opt, FIGURES_DIR / "fig04_gmm_bic_benchmark.png")
    plot_roles_and_hybrids(df_out, FIGURES_DIR / "fig05_player_roles_pca_hybrid.png")
    plot_roles_radars(z_means, FIGURES_DIR / "fig06_roles_radar_profiles.png")

    # Affichage synthétique vérifié
    print("=== PHASE 3 (GMM & PROFILS HYBRIDES) TERMINÉE ET VÉRIFIÉE ===")
    sel = benchmark_payload["selected_model"]
    print(f"Modèle retenu : GMM (covariance='full', K={k_opt})")
    print(f"BIC = {sel['bic']:.1f} | AIC = {sel['aic']:.1f} | Silhouette = {sel['silhouette']:.4f} | DB = {sel['davies_bouldin']:.4f} | CH = {sel['calinski_harabasz']:.1f}")
    print(f"Concordance ARI (K=9) : GMM vs KMeans = {ari_matrix['GMM_vs_KMeans']} | GMM vs Ward = {ari_matrix['GMM_vs_CAH_Ward']} | KMeans vs Ward = {ari_matrix['KMeans_vs_CAH_Ward']}")
    print(f"Profils hybrides détectés (p1 < 75% & p2 >= 20%) : {sel['n_hybrids']} / {len(df_out)} ({sel['hybrid_pct']} %)")

    print("\n--- Répartition des 9 rôles découverts ---")
    for rs in role_summaries:
        print(
            f"  [C{rs['cluster_id']}] {rs['name']:36s} | n={rs['count']:4d} ({rs['share_pct']:4.1f}%) | "
            f"Pureté={rs['mean_purity_pct']:4.1f}% | Hybrides={rs['hybrid_pct']:4.1f}%"
        )

    print("\n--- Top 6 combinaisons hybrides les plus fréquentes ---")
    for pair, cnt in list(top_hybrid_pairs.items())[:6]:
        print(f"  {pair:48s} : {cnt} joueurs-saisons")

    print("\n--- Études de cas réelles (Joueurs purs & hybrides) ---")
    print(pd.DataFrame(case_studies).to_string(index=False))


if __name__ == "__main__":
    run_phase3()
