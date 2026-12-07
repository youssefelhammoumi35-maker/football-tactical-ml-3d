"""
src/validation.py
Phase 4 : Validation croisée supervisée (5-fold CV stratifiée) & Feature Importance
  - Évaluation de la séparabilité des 9 rôles GMM à partir des 36 variables tactiques
  - 4 classifieurs benchmarkés en StratifiedKFold(n_splits=5, shuffle=True, random_state=42) :
      1. LogisticRegression (Pipeline avec StandardScaler dans chaque fold -> 0 data leakage)
      2. RandomForestClassifier
      3. ExtraTreesClassifier
      4. HistGradientBoostingClassifier
  - Métriques : Accuracy, Macro-F1, Weighted-F1, Cohen's Kappa, Log-Loss
  - Analyse fine : Matrice de confusion normalisée + Accuracy Profils Purs vs Profils Hybrides
  - Extraction des Top 15 variables discriminantes (RandomForest MDI + Permutation Importance)
  - Sauvegarde du meilleur classifieur (models/best_role_classifier.joblib) + 2 figures 300 DPI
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
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURE_LABELS_FR,
    FIGURES_DIR,
    MODELS_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
    TACTICAL_FEATURES,
    TACTICAL_PILLARS,
)


PILLAR_COLORS: dict[str, str] = {
    "Création & Finition": "#f97316",
    "Progression & Percussion": "#eab308",
    "Passes & Distribution": "#0ea5e9",
    "Occupation Spatiale (Touches)": "#8b5cf6",
    "Activité Défensive & Duels": "#10b981",
}


def feature_to_pillar(feat: str) -> str:
    for pillar, cols in TACTICAL_PILLARS.items():
        if feat in cols:
            return pillar
    return "Autre"


def build_models() -> dict[str, object]:
    """Définit les 4 classifieurs supervisés avec pipelines étanches (0 data leakage)."""
    return {
        "LogisticRegression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        C=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.1,
            max_leaf_nodes=31,
            random_state=RANDOM_STATE,
        ),
    }


def plot_cv_and_confusion(
    cv_results: list[dict],
    cm_norm: np.ndarray,
    ordered_short_names: list[str],
    best_name: str,
    best_acc: float,
    out_path,
) -> None:
    """Figure 7 : Benchmark 5-fold CV (4 classifieurs) + Matrice de confusion normalisée."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.0, 1.25]}, dpi=300)

    # Sous-graphique 1 : Barplot groupé (Accuracy & Macro-F1 avec écarts-types 5-fold)
    names = [r["model"] for r in cv_results]
    accs = [r["accuracy_mean"] * 100 for r in cv_results]
    acc_stds = [r["accuracy_std"] * 100 for r in cv_results]
    f1s = [r["f1_macro_mean"] * 100 for r in cv_results]
    f1_stds = [r["f1_macro_std"] * 100 for r in cv_results]

    x = np.arange(len(names))
    w = 0.34
    b1 = ax1.bar(x - w / 2, accs, w, yerr=acc_stds, capsize=4, color="#0ea5e9", edgecolor="#0f172a", linewidth=0.6, label="Accuracy (%)")
    b2 = ax1.bar(x + w / 2, f1s, w, yerr=f1_stds, capsize=4, color="#10b981", edgecolor="#0f172a", linewidth=0.6, label="Macro-F1 (%)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.55, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=12, ha="right", fontweight="bold")
    ax1.set_ylim(75, 102)
    ax1.set_ylabel("Score hors-échantillon 5-fold CV (%)")
    ax1.set_title("Validation croisée stratifiée 5-fold (36 variables → 9 rôles)", fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True)

    # Sous-graphique 2 : Matrice de confusion normalisée (ordonnée Défense → Attaque)
    sns.heatmap(
        cm_norm * 100.0,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=ordered_short_names,
        yticklabels=ordered_short_names,
        ax=ax2,
        cbar_kws={"label": "Taux de rappel par rôle (%)"},
        linewidths=0.4,
        linecolor="#e2e8f0",
        annot_kws={"size": 8.4, "weight": "bold"},
    )
    ax2.set_title(
        f"Matrice de confusion hors-échantillon ({best_name} — Acc = {best_acc * 100:.2f} %)",
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Rôle prédit")
    ax2.set_ylabel("Rôle réel (GMM)")
    ax2.tick_params(axis="x", rotation=30)
    ax2.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(imp_df: pd.DataFrame, out_path) -> None:
    """Figure 8 : Top 15 variables discriminantes (Permutation Importance & RF MDI) par pilier."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.8), dpi=300)

    # Panneau gauche : Permutation Importance (meilleur modèle, non biaisée)
    top_perm = imp_df.nlargest(15, "perm_importance").iloc[::-1]
    colors_p = [PILLAR_COLORS.get(p, "#64748b") for p in top_perm["pillar"]]
    ax1.barh(
        top_perm["label_fr"],
        top_perm["perm_importance"] * 100.0,
        xerr=top_perm["perm_std"] * 100.0,
        color=colors_p,
        edgecolor="#0f172a",
        linewidth=0.5,
        alpha=0.9,
        capsize=3,
    )
    for i, (v, err) in enumerate(zip(top_perm["perm_importance"] * 100.0, top_perm["perm_std"] * 100.0)):
        ax1.text(v + err + 0.14, i, f"{v:.2f} pts", va="center", fontsize=8.3, fontweight="bold")
    ax1.set_xlim(0, float((top_perm["perm_importance"] + top_perm["perm_std"]).max() * 100.0) + 1.35)
    ax1.set_title("Top 15 — Permutation Importance (perte d'Accuracy hors-échantillon)", fontweight="bold", pad=10)
    ax1.set_xlabel("Baisse moyenne d'Accuracy si variable permutée (points de %)")

    # Panneau droit : Random Forest MDI (Gini importance)
    top_rf = imp_df.nlargest(15, "rf_importance").iloc[::-1]
    colors_r = [PILLAR_COLORS.get(p, "#64748b") for p in top_rf["pillar"]]
    ax2.barh(
        top_rf["label_fr"],
        top_rf["rf_importance"] * 100.0,
        color=colors_r,
        edgecolor="#0f172a",
        linewidth=0.5,
        alpha=0.9,
    )
    for i, v in enumerate(top_rf["rf_importance"] * 100.0):
        ax2.text(v + 0.10, i, f"{v:.2f} %", va="center", fontsize=8.3, fontweight="bold")
    ax2.set_title("Top 15 — Importance Intrinsèque (Random Forest — MDI)", fontweight="bold", pad=10)
    ax2.set_xlabel("Contribution relative à la séparation des rôles (%)")

    # Légende commune des 5 piliers tactiques
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=col, ec="#0f172a", lw=0.5, label=pil)
        for pil, col in PILLAR_COLORS.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True, fontsize=9.2, bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_phase4() -> None:
    """Exécute la Phase 4 complète : 5-fold CV, matrice de confusion, feature importance, exports."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
    gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
    role_meta = gmm_art["role_metadata"]
    ordered_cids = sorted(role_meta.keys(), key=lambda c: role_meta[c]["order"])
    ordered_short = [role_meta[c]["short"] for c in ordered_cids]

    # Features tactiques (36 variables Per 90 / ratios) -> cible = Cluster_ID (9 rôles GMM)
    X = df[TACTICAL_FEATURES].to_numpy(dtype=float)
    y = df["Cluster_ID"].to_numpy(dtype=int)
    is_hybrid = df["Is_Hybrid"].to_numpy(dtype=bool)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()

    cv_results: list[dict] = []
    oof_preds: dict[str, np.ndarray] = {}
    oof_probas: dict[str, np.ndarray] = {}

    for name, model in models.items():
        t0 = time.perf_counter()
        fold_acc, fold_f1m, fold_f1w, fold_kappa, fold_ll = [], [], [], [], []
        pred_oof = np.zeros(len(y), dtype=int)
        proba_oof = np.zeros((len(y), len(ordered_cids)), dtype=float)

        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_va = X[train_idx], X[val_idx]
            y_tr, y_va = y[train_idx], y[val_idx]

            # Clonage propre via nouvelle instance du dictionnaire pour zéro état partagé
            clf = build_models()[name]
            clf.fit(X_tr, y_tr)
            p_va = clf.predict(X_va)
            pr_va = clf.predict_proba(X_va)

            pred_oof[val_idx] = p_va
            proba_oof[val_idx] = pr_va

            fold_acc.append(accuracy_score(y_va, p_va))
            fold_f1m.append(f1_score(y_va, p_va, average="macro"))
            fold_f1w.append(f1_score(y_va, p_va, average="weighted"))
            fold_kappa.append(cohen_kappa_score(y_va, p_va))
            fold_ll.append(log_loss(y_va, pr_va, labels=list(range(len(ordered_cids)))))

        elapsed = time.perf_counter() - t0
        acc_pure = float(accuracy_score(y[~is_hybrid], pred_oof[~is_hybrid]))
        acc_hyb = float(accuracy_score(y[is_hybrid], pred_oof[is_hybrid]))

        cv_results.append(
            {
                "model": name,
                "accuracy_mean": round(float(np.mean(fold_acc)), 4),
                "accuracy_std": round(float(np.std(fold_acc)), 4),
                "f1_macro_mean": round(float(np.mean(fold_f1m)), 4),
                "f1_macro_std": round(float(np.std(fold_f1m)), 4),
                "f1_weighted_mean": round(float(np.mean(fold_f1w)), 4),
                "kappa_mean": round(float(np.mean(fold_kappa)), 4),
                "log_loss_mean": round(float(np.mean(fold_ll)), 4),
                "accuracy_pure_players": round(acc_pure, 4),
                "accuracy_hybrid_players": round(acc_hyb, 4),
                "train_time_sec": round(elapsed, 2),
            }
        )
        print(
            f"[CV 5-fold] {name:20s} | Acc={np.mean(fold_acc):.4f} | F1-Macro={np.mean(fold_f1m):.4f} | {elapsed:.1f}s",
            flush=True,
        )
        oof_preds[name] = pred_oof
        oof_probas[name] = proba_oof

    cv_results.sort(key=lambda r: r["f1_macro_mean"], reverse=True)
    best_model_name = cv_results[0]["model"]
    best_pred_oof = oof_preds[best_model_name]

    # Matrice de confusion ordonnée de la défense vers l'attaque
    cm_raw = confusion_matrix(y, best_pred_oof, labels=ordered_cids)
    cm_norm = cm_raw.astype(float) / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1)

    # Rapport détaillé par rôle (sur prédictions hors-échantillon OOF)
    cls_rep = classification_report(
        y,
        best_pred_oof,
        labels=ordered_cids,
        target_names=ordered_short,
        output_dict=True,
    )
    per_role_metrics = [
        {
            "cluster_id": int(cid),
            "role_short": role_meta[cid]["short"],
            "role_name": role_meta[cid]["name"],
            "precision": round(float(cls_rep[role_meta[cid]["short"]]["precision"]), 4),
            "recall": round(float(cls_rep[role_meta[cid]["short"]]["recall"]), 4),
            "f1": round(float(cls_rep[role_meta[cid]["short"]]["f1-score"]), 4),
            "support": int(cls_rep[role_meta[cid]["short"]]["support"]),
        }
        for cid in ordered_cids
    ]

    # Top confusions hors diagonale (vérification qu'elles concernent des rôles tactiquement adjacents)
    off_diag_pairs = []
    for i, cid_true in enumerate(ordered_cids):
        for j, cid_pred in enumerate(ordered_cids):
            if i != j and cm_raw[i, j] > 0:
                off_diag_pairs.append(
                    {
                        "true_role": role_meta[cid_true]["short"],
                        "pred_role": role_meta[cid_pred]["short"],
                        "count": int(cm_raw[i, j]),
                        "rate_pct": round(float(cm_norm[i, j] * 100.0), 2),
                    }
                )
    off_diag_pairs.sort(key=lambda d: d["count"], reverse=True)

    # Feature Importance :
    #   1) RandomForest MDI (sur l'ensemble des 36 variables)
    #   2) Permutation Importance (sur le fold de validation 1 du meilleur modèle -> 0 leakage!)
    rf_full = build_models()["RandomForest"]
    rf_full.fit(X, y)
    rf_imp = rf_full.feature_importances_

    tr0, va0 = next(skf.split(X, y))
    best_fold_clf = build_models()[best_model_name]
    best_fold_clf.fit(X[tr0], y[tr0])
    perm = permutation_importance(
        best_fold_clf,
        X[va0],
        y[va0],
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
        scoring="accuracy",
    )

    imp_df = pd.DataFrame(
        {
            "feature": TACTICAL_FEATURES,
            "label_fr": [FEATURE_LABELS_FR.get(f, f) for f in TACTICAL_FEATURES],
            "pillar": [feature_to_pillar(f) for f in TACTICAL_FEATURES],
            "rf_importance": rf_imp,
            "perm_importance": perm.importances_mean,
            "perm_std": perm.importances_std,
        }
    ).sort_values("perm_importance", ascending=False)

    # Entraînement final du meilleur classifieur sur l'ensemble des données et sauvegarde
    best_clf_final = build_models()[best_model_name]
    best_clf_final.fit(X, y)
    joblib.dump(
        {
            "model_name": best_model_name,
            "model": best_clf_final,
            "tactical_features": TACTICAL_FEATURES,
            "ordered_cids": ordered_cids,
            "role_metadata": role_meta,
            "cv_accuracy": cv_results[0]["accuracy_mean"],
            "cv_f1_macro": cv_results[0]["f1_macro_mean"],
        },
        MODELS_DIR / "best_role_classifier.joblib",
    )

    # Sauvegarde JSON complète (pour rapport & onglet Benchmarks de l'app 3D)
    validation_payload = {
        "n_splits": 5,
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_classes": len(ordered_cids),
        "best_model": best_model_name,
        "cv_benchmark": cv_results,
        "per_role_metrics": per_role_metrics,
        "confusion_matrix_ordered_labels": ordered_short,
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_norm_pct": np.round(cm_norm * 100.0, 2).tolist(),
        "top_off_diagonal_confusions": off_diag_pairs[:8],
        "feature_importance": [
            {
                "feature": row["feature"],
                "label_fr": row["label_fr"],
                "pillar": row["pillar"],
                "perm_importance": round(float(row["perm_importance"]), 5),
                "perm_std": round(float(row["perm_std"]), 5),
                "rf_importance": round(float(row["rf_importance"]), 5),
            }
            for _, row in imp_df.iterrows()
        ],
        "pillar_importance_share_pct": (
            imp_df.groupby("pillar")["rf_importance"].sum().sort_values(ascending=False) * 100.0
        )
        .round(2)
        .to_dict(),
    }
    with open(OUTPUT_DIR / "validation_summary.json", "w", encoding="utf-8") as f:
        json.dump(validation_payload, f, indent=2, ensure_ascii=False)

    # Export des 2 figures 300 DPI
    plot_cv_and_confusion(
        cv_results,
        cm_norm,
        ordered_short,
        best_model_name,
        cv_results[0]["accuracy_mean"],
        FIGURES_DIR / "fig07_cv_benchmark_confusion.png",
    )
    plot_feature_importance(imp_df, FIGURES_DIR / "fig08_feature_importance.png")

    # Affichage synthétique vérifié
    print("=== PHASE 4 (VALIDATION CROISÉE 5-FOLD & FEATURE IMPORTANCE) TERMINÉE ===")
    print(f"Meilleur classifieur : {best_model_name}")
    print("\n--- Benchmark 5-fold Stratified CV (36 variables tactiques -> 9 rôles GMM) ---")
    print(
        pd.DataFrame(cv_results)[
            [
                "model",
                "accuracy_mean",
                "accuracy_std",
                "f1_macro_mean",
                "kappa_mean",
                "log_loss_mean",
                "accuracy_pure_players",
                "accuracy_hybrid_players",
                "train_time_sec",
            ]
        ].to_string(index=False)
    )

    print(f"\n--- Performance par rôle ({best_model_name}, prédictions hors-échantillon OOF) ---")
    print(pd.DataFrame(per_role_metrics)[["role_short", "precision", "recall", "f1", "support"]].to_string(index=False))

    print("\n--- Top 6 confusions hors diagonale ---")
    for p in off_diag_pairs[:6]:
        print(f"  {p['true_role']:20s} -> {p['pred_role']:20s} : {p['count']:3d} joueurs ({p['rate_pct']:.1f}%)")

    print("\n--- Top 10 Variables les plus discriminantes (Permutation Importance & RF MDI) ---")
    print(
        imp_df[["label_fr", "pillar", "perm_importance", "rf_importance"]]
        .head(10)
        .to_string(index=False)
    )
    print("\n--- Poids cumulé par Pilier Tactique (RF MDI) ---")
    for pil, share in validation_payload["pillar_importance_share_pct"].items():
        print(f"  {pil:32s} : {share:.2f} %")


if __name__ == "__main__":
    run_phase4()
