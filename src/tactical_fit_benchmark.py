"""
src/tactical_fit_benchmark.py
Objectif 3 — Benchmark scientifique de 6 algorithmes ML pour l'adéquation Joueur <-> Équipe (Tactical Fit)

Protocole strict sans fuite de données (GroupKFold 5-fold groupé par club `Squad`) :
  - Aucun club du jeu de validation n'est vu à l'entraînement.
  - Pour chaque couple (Équipe-saison de test c, Rôle r), on évalue la capacité de chaque algorithme
    à distinguer les joueurs évoluant dans le style tactique du club c des joueurs du MÊME rôle
    évoluant dans d'autres philosophies de jeu.

6 algorithmes comparés :
  1. k-NN Cosinus (36D brut)                  [Baseline géométrique]
  2. Distance de Mahalanobis (Covariance 36D) [Métrique ellipsoïdale]
  3. LogisticRegression (Style-Affinity)      [Supervisé linéaire probabiliste]
  4. RandomForest (Style-Affinity)            [Supervisé forêts aléatoires]
  5. HistGradientBoosting (Style-Affinity)    [Supervisé gradient boosting]
  6. TacticalFit Hybride (Noyau 36D + HGB + GMM) [Modèle hybride complet]

Métriques hors-échantillon : ROC-AUC, Precision@10, NDCG@10, Style Separation Gap.
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ndcg_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
    TACTICAL_FEATURES,
)
from src.team_styles import STYLE_FEATURES


def evaluate_ranking_metrics(
    y_true_style: np.ndarray,
    role_ids: np.ndarray,
    score_matrix: np.ndarray,
    n_styles: int = 5,
    n_roles: int = 9,
) -> dict[str, float]:
    """
    Évalue un modèle produisant score_matrix de forme (N_players, N_styles) :
    Pour chaque (style s, rôle r), mesure ROC-AUC, Precision@10, NDCG@10 et Separation Gap
    au sein des joueurs du MÊME rôle r (donc pas de triche par poste !).
    """
    aucs, p10s, ndcgs, gaps = [], [], [], []
    for r in range(n_roles):
        r_mask = role_ids == r
        if r_mask.sum() < 30:
            continue
        y_r = y_true_style[r_mask]
        sc_r = score_matrix[r_mask]
        for s in range(n_styles):
            y_bin = (y_r == s).astype(int)
            n_pos = int(y_bin.sum())
            n_neg = int((1 - y_bin).sum())
            if n_pos < 5 or n_neg < 5:
                continue
            scores_s = sc_r[:, s]
            aucs.append(roc_auc_score(y_bin, scores_s))

            # Top-10 Precision
            top10_idx = np.argsort(-scores_s)[:10]
            p10s.append(float(y_bin[top10_idx].mean()))

            # NDCG@10 (scores normalisés positifs pour sklearn)
            s_min, s_max = float(scores_s.min()), float(scores_s.max())
            s_norm = (scores_s - s_min) / max(s_max - s_min, 1e-9)
            ndcgs.append(float(ndcg_score([y_bin], [s_norm], k=10)))

            # Separation Gap (moyenne positifs - moyenne négatifs en écart-types)
            std_s = float(scores_s.std()) + 1e-9
            gaps.append(float((scores_s[y_bin == 1].mean() - scores_s[y_bin == 0].mean()) / std_s))

    return {
        "roc_auc": round(float(np.mean(aucs)), 4),
        "precision_at_10": round(float(np.mean(p10s) * 100.0), 2),
        "ndcg_at_10": round(float(np.mean(ndcgs)), 4),
        "separation_gap_sigma": round(float(np.mean(gaps)), 3),
    }


def plot_tactical_fit_benchmark(bench_rows: list[dict], out_path) -> None:
    """Figure 14 : Benchmark comparatif de 6 algorithmes ML pour l'Objectif 3 (Tactical Fit)."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=300)

    df = pd.DataFrame(bench_rows)
    x = np.arange(len(df))
    w = 0.34

    # Panneau 1 : ROC-AUC & NDCG@10 (hors-échantillon 5-fold GroupKFold)
    b1 = ax1.bar(x - w / 2, df["roc_auc"] * 100, w, color="#2563eb", edgecolor="#0f172a", lw=0.5, label="ROC-AUC (%)")
    b2 = ax1.bar(x + w / 2, df["ndcg_at_10"] * 100, w, color="#10b981", edgecolor="#0f172a", lw=0.5, label="NDCG@10 (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df["short_name"], rotation=16, ha="right", fontweight="bold")
    ax1.set_ylim(25, 102)
    ax1.set_ylabel("Score hors-échantillon (%)")
    ax1.set_title("Objectif 3 (Tactical Fit) — ROC-AUC & NDCG@10 (5-fold GroupKFold par club)", fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=True)

    # Panneau 2 : Precision@10 (%) et Separation Gap (σ)
    ax2_r = ax2.twinx()
    colors = ["#f59e0b" if i == 0 else "#38bdf8" for i in range(len(df))]
    b3 = ax2.bar(x, df["precision_at_10"], 0.52, color=colors, edgecolor="#0f172a", lw=0.6, alpha=0.88, label="Precision@10 (%) [barre]")
    l1 = ax2_r.plot(x, df["separation_gap_sigma"], color="#ef4444", marker="o", linewidth=2.3, markersize=6, label="Séparation Intra/Inter-Style (σ) [courbe]")
    for i, v in enumerate(df["precision_at_10"]):
        ax2.text(i, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")
    ax2.set_xticks(x)
    ax2.set_xticklabels(df["short_name"], rotation=16, ha="right", fontweight="bold")
    ax2.set_ylim(0, 100)
    ax2_r.set_ylim(0, max(df["separation_gap_sigma"]) * 1.32)
    ax2.set_ylabel("Precision@10 (%)", fontweight="bold")
    ax2_r.set_ylabel("Separation Gap (σ)", color="#dc2626", fontweight="bold")
    ax2.set_title("Qualité du Top 10 Recrues & Pouvoir Discriminant Style (Or = Gagnant)", fontweight="bold", pad=10)
    h1, lbl1 = ax2.get_legend_handles_labels()
    h2, lbl2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lbl1 + lbl2, loc="upper right", frameon=True, fontsize=8.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_objective3_benchmark() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df_players = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
    X_scaled = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
    df_teams = pd.read_csv(OUTPUT_DIR / "teams_clustered.csv")
    fit_art = joblib.load(MODELS_DIR / "tactical_fit_engine.joblib")

    feat_weights = np.asarray(fit_art["feature_weights"], dtype=float)
    feat_weights = feat_weights / np.mean(feat_weights)
    sqrt_w = np.sqrt(feat_weights)

    # Jointure joueurs <-> style d'équipe réel (pour évaluation hors-échantillon)
    merged = df_players[["Squad", "Comp", "Season", "Cluster_ID", "Min"]].merge(
        df_teams[["Squad", "Comp", "Season", "Style_ID"] + STYLE_FEATURES],
        on=["Squad", "Comp", "Season"],
        how="inner",
    )
    assert len(merged) == len(df_players)

    y_style = merged["Style_ID"].to_numpy(dtype=int)
    role_ids = merged["Cluster_ID"].to_numpy(dtype=int)
    minutes = merged["Min"].to_numpy(dtype=float)
    groups = merged["Squad"].to_numpy()
    n_samples = len(df_players)
    n_styles = 5
    n_roles = 9

    # Matrices OOF (Out-Of-Fold) de forme (N, 5 styles) pour chaque algorithme
    algo_specs = [
        ("k-NN Cosinus (36D)", "k-NN Cosinus", "Géométrique (Baseline)"),
        ("Mahalanobis (Covariance 36D)", "Mahalanobis", "Métrique Ellipsoïdale"),
        ("TacticalFit Kernel 36D (Noyau FI)", "Kernel 36D (FI)", "Non-paramétrique pondéré"),
        ("LogisticRegression (Style-Affinity)", "LogisticReg", "Supervisé Linéaire"),
        ("RandomForest (Style-Affinity)", "RandomForest", "Supervisé Forêts"),
        ("HistGradientBoosting (Style-Affinity)", "HistGradBoost", "Supervisé Boosting"),
        ("Hybride TacticalFit (Kernel + LogReg)", "Hybride (Kernel+LR)", "Ensemble Hybride"),
    ]
    oof_scores: dict[str, np.ndarray] = {name: np.zeros((n_samples, n_styles), dtype=float) for name, _, _ in algo_specs}
    timings: dict[str, float] = {name: 0.0 for name, _, _ in algo_specs}

    gkf = GroupKFold(n_splits=5)
    # Matrice étendue pour les classifieurs supervisés : 36 features tactiques + 9 probabilités GMM
    prob_cols = [f"Prob_C{i}" for i in range(n_roles)]
    X_sup = np.hstack([X_scaled, df_players[prob_cols].to_numpy(dtype=float)])

    for tr_idx, va_idx in gkf.split(X_scaled, y_style, groups=groups):
        X_tr, X_va = X_scaled[tr_idx], X_scaled[va_idx]
        y_tr = y_style[tr_idx]
        r_tr, r_va = role_ids[tr_idx], role_ids[va_idx]
        m_tr = minutes[tr_idx]

        # Précalcul des prototypes (style s, rôle r) uniquement sur le fold d'entraînement
        protos = np.zeros((n_styles, n_roles, X_scaled.shape[1]), dtype=float)
        for s in range(n_styles):
            for r in range(n_roles):
                mask = (y_tr == s) & (r_tr == r)
                if mask.sum() >= 3:
                    protos[s, r] = np.average(X_tr[mask], axis=0, weights=m_tr[mask])
                else:
                    rmask = r_tr == r
                    protos[s, r] = X_tr[rmask].mean(axis=0) if rmask.sum() > 0 else 0.0

        # 1. k-NN Cosinus (36D brut)
        t0 = time.perf_counter()
        va_norms = np.linalg.norm(X_va, axis=1, keepdims=True) + 1e-9
        for s in range(n_styles):
            p_mat = protos[s, r_va]
            p_norms = np.linalg.norm(p_mat, axis=1) + 1e-9
            oof_scores["k-NN Cosinus (36D)"][va_idx, s] = np.sum(X_va * p_mat, axis=1) / (va_norms[:, 0] * p_norms)
        timings["k-NN Cosinus (36D)"] += time.perf_counter() - t0

        # 2. Distance de Mahalanobis (covariance régularisée par rôle sur train)
        t0 = time.perf_counter()
        inv_covs = {}
        for r in range(n_roles):
            rm = r_tr == r
            cov = np.cov(X_tr[rm], rowvar=False) + 0.15 * np.eye(X_scaled.shape[1])
            inv_covs[r] = np.linalg.inv(cov)
        for s in range(n_styles):
            sc_vec = np.zeros(len(va_idx), dtype=float)
            for r in range(n_roles):
                loc = np.where(r_va == r)[0]
                if len(loc) == 0:
                    continue
                diff = X_va[loc] - protos[s, r]
                d2 = np.einsum("ij,jk,ik->i", diff, inv_covs[r], diff)
                sc_vec[loc] = -np.sqrt(np.maximum(d2, 0.0))
            oof_scores["Mahalanobis (Covariance 36D)"][va_idx, s] = sc_vec
        timings["Mahalanobis (Covariance 36D)"] += time.perf_counter() - t0

        # 3. TacticalFit Kernel 36D pondéré par Feature Importance (cosinus pondéré + RBF)
        t0 = time.perf_counter()
        X_va_w = X_va * sqrt_w
        va_w_norm = np.linalg.norm(X_va_w, axis=1) + 1e-9
        for s in range(n_styles):
            p_w = protos[s, r_va] * sqrt_w
            p_w_norm = np.linalg.norm(p_w, axis=1) + 1e-9
            cos_w = np.sum(X_va_w * p_w, axis=1) / (va_w_norm * p_w_norm)
            w_dist = np.sqrt(np.mean((X_va_w - p_w) ** 2, axis=1))
            rbf = np.exp(-0.5 * (w_dist / 1.35) ** 2)
            oof_scores["TacticalFit Kernel 36D (Noyau FI)"][va_idx, s] = 0.55 * (0.5 * (cos_w + 1.0)) + 0.45 * rbf
        timings["TacticalFit Kernel 36D (Noyau FI)"] += time.perf_counter() - t0

        # 4. LogisticRegression (Style-Affinity supervisé)
        t0 = time.perf_counter()
        lr = LogisticRegression(max_iter=1000, C=0.5, random_state=RANDOM_STATE)
        lr.fit(X_sup[tr_idx], y_tr)
        oof_scores["LogisticRegression (Style-Affinity)"][va_idx] = lr.predict_proba(X_sup[va_idx])
        timings["LogisticRegression (Style-Affinity)"] += time.perf_counter() - t0

        # 5. RandomForest (Style-Affinity supervisé)
        t0 = time.perf_counter()
        rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=1)
        rf.fit(X_sup[tr_idx], y_tr)
        oof_scores["RandomForest (Style-Affinity)"][va_idx] = rf.predict_proba(X_sup[va_idx])
        timings["RandomForest (Style-Affinity)"] += time.perf_counter() - t0

        # 6. HistGradientBoosting (Style-Affinity supervisé)
        t0 = time.perf_counter()
        hgb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.07, max_leaf_nodes=31, random_state=RANDOM_STATE)
        hgb.fit(X_sup[tr_idx], y_tr)
        oof_scores["HistGradientBoosting (Style-Affinity)"][va_idx] = hgb.predict_proba(X_sup[va_idx])
        timings["HistGradientBoosting (Style-Affinity)"] += time.perf_counter() - t0

        # 7. Hybride TacticalFit (Kernel FI + LogisticRegression Style-Affinity)
        oof_scores["Hybride TacticalFit (Kernel + LogReg)"][va_idx] = (
            0.30 * oof_scores["TacticalFit Kernel 36D (Noyau FI)"][va_idx]
            + 0.70 * oof_scores["LogisticRegression (Style-Affinity)"][va_idx]
        )
        timings["Hybride TacticalFit (Kernel + LogReg)"] = (
            timings["TacticalFit Kernel 36D (Noyau FI)"] + timings["LogisticRegression (Style-Affinity)"]
        )

    # Évaluation scientifique hors-échantillon de tous les modèles
    bench_rows = []
    for full_name, short_name, family in algo_specs:
        metrics = evaluate_ranking_metrics(y_style, role_ids, oof_scores[full_name], n_styles=n_styles, n_roles=n_roles)
        bench_rows.append(
            {
                "algorithm": full_name,
                "short_name": short_name,
                "family": family,
                **metrics,
                "time_sec": round(timings[full_name], 2),
            }
        )

    bench_rows.sort(key=lambda r: (r["roc_auc"], r["ndcg_at_10"]), reverse=True)
    best_algo = bench_rows[0]["algorithm"]

    # Entraînement final du meilleur modèle supervisé d'affinité de style (LogisticRegression L2) pour la production
    lr_final = LogisticRegression(max_iter=1000, C=0.5, random_state=RANDOM_STATE)
    lr_final.fit(X_sup, y_style)
    joblib.dump(
        {
            "style_affinity_model": lr_final,
            "style_affinity_name": "LogisticRegression (L2, C=0.5)",
            "best_algorithm": best_algo,
            "benchmark": bench_rows,
        },
        MODELS_DIR / "style_affinity_model.joblib",
    )

    payload = {
        "protocol": "5-fold GroupKFold par club (Squad) — 0 data leakage entre clubs train/test",
        "n_players_evaluated": int(n_samples),
        "n_styles": n_styles,
        "n_roles": n_roles,
        "best_algorithm": best_algo,
        "benchmark": bench_rows,
    }
    with open(OUTPUT_DIR / "tactical_fit_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    plot_tactical_fit_benchmark(bench_rows, FIGURES_DIR / "fig14_tactical_fit_ml_benchmark.png")

    print("=== BENCHMARK OBJECTIF 3 (TACTICAL FIT — 7 ALGORITHMES ML) TERMINÉ ===")
    print(f"Meilleur algorithme : {best_algo}")
    print(
        pd.DataFrame(bench_rows)[
            ["short_name", "family", "roc_auc", "precision_at_10", "ndcg_at_10", "separation_gap_sigma", "time_sec"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run_objective3_benchmark()
