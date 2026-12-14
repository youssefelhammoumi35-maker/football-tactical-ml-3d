"""
src/generate_full_evaluation_pack.py
Génère le dossier complet d'évaluation comparative pour les 3 axes du projet :
  - Courbes ROC (Macro-Average One-vs-Rest) de toutes les méthodes comparées
  - Accuracy, Macro-F1, ROC-AUC, Log-Loss / Precision@10
  - Matrices de confusion normalisées (%) pour chaque axe (Axe 1 : 9x9, Axe 2 : 5x5, Axe 3 : 5x5)
  - 3 figures haute résolution (300 DPI) dans reports/figures/ + JSON détaillé dans output_prepared/.
"""
from __future__ import annotations

import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, auc, confusion_matrix, f1_score, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

from src.config import FIGURES_DIR, MODELS_DIR, OUTPUT_DIR, RANDOM_STATE, TACTICAL_FEATURES
from src.team_styles import STYLE_FEATURES

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})


def compute_macro_roc(y_true: np.ndarray, probs: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Calcule la courbe ROC Macro-Average (One-vs-Rest) et l'AUC associée."""
    y_bin = label_binarize(y_true, classes=classes)
    fpr_grid = np.linspace(0.0, 1.0, 200)
    mean_tpr = np.zeros_like(fpr_grid)
    for i in range(len(classes)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        mean_tpr += np.interp(fpr_grid, fpr, tpr)
    mean_tpr /= len(classes)
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0
    macro_auc = float(auc(fpr_grid, mean_tpr))
    return fpr_grid, mean_tpr, macro_auc


def plot_roc_and_cm(
    roc_entries: list[dict],
    cm_pct: np.ndarray,
    labels: list[str],
    title_roc: str,
    title_cm: str,
    out_path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=300)
    colors = ["#1e3a8a", "#047857", "#d97706", "#7c3aed", "#0284c7", "#dc2626", "#64748b"]

    # Panel 1 : Courbes ROC
    for i, entry in enumerate(roc_entries):
        lw = 2.6 if i == 0 else 1.7
        ls = "-" if i < 4 else "--"
        ax1.plot(
            entry["fpr"],
            entry["tpr"],
            color=colors[i % len(colors)],
            lw=lw,
            ls=ls,
            label=f"{entry['name']} (AUC = {entry['roc_auc']:.4f})",
        )
    ax1.plot([0, 1], [0, 1], color="#94a3b8", lw=1.2, ls=":", label="Aléatoire (AUC = 0.5000)")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("Taux de Faux Positifs (FPR)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Taux de Vrais Positifs (TPR)", fontsize=10.5, fontweight="bold")
    ax1.set_title(title_roc, fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    # Panel 2 : Matrice de confusion normalisée (plus foncé = plus dense)
    im = ax2.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("% de la classe réelle", fontsize=9)
    ax2.set_xticks(range(len(labels)))
    ax2.set_yticks(range(len(labels)))
    ax2.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.set_xlabel("Classe Prédite", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Classe Réelle", fontsize=10.5, fontweight="bold")
    ax2.set_title(title_cm, fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)

    for r in range(len(labels)):
        for c in range(len(labels)):
            v = cm_pct[r, c]
            if v >= 0.5:
                txt_col = "white" if v >= 50.0 else "#0f172a"
                ax2.text(c, r, f"{v:.1f}%", ha="center", va="center", color=txt_col, fontsize=7.8, fontweight="bold" if r == c else "normal")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def eval_axe1(df_train: pd.DataFrame, prep_pipeline, role_meta: dict) -> dict:
    print("[AXE 1] Calcul ROC, Accuracy & Matrice de Confusion (5-fold Stratified CV, 9 postes)...", flush=True)
    t0 = time.time()
    X_raw = df_train[TACTICAL_FEATURES].copy()
    y = df_train["Cluster_ID"].to_numpy(dtype=int)
    ordered_cids = sorted(role_meta.keys(), key=lambda c: role_meta[c]["order"])
    ordered_labels = [str(role_meta[c]["short"]) for c in ordered_cids]
    classes = np.sort(np.unique(y))

    X_win = prep_pipeline.named_steps["winsorizer"].transform(
        prep_pipeline.named_steps["imputer"].transform(X_raw)
    )

    models = {
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=8, learning_rate=0.07, random_state=RANDOM_STATE),
        "LogisticRegression": lambda: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=600, C=1.0, random_state=RANDOM_STATE))]),
        "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=220, max_depth=22, min_samples_leaf=2, n_jobs=1, random_state=RANDOM_STATE),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=220, max_depth=22, min_samples_leaf=2, n_jobs=1, random_state=RANDOM_STATE),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = {name: np.zeros((len(y), len(classes))) for name in models}

    for tr_i, va_i in skf.split(X_win, y):
        for name, factory in models.items():
            clf = factory()
            clf.fit(X_win[tr_i], y[tr_i])
            oof_probs[name][va_i] = clf.predict_proba(X_win[va_i])

    summary_rows = []
    roc_entries = []
    for name in models:
        probs = oof_probs[name]
        preds = classes[np.argmax(probs, axis=1)]
        fpr, tpr, macro_auc = compute_macro_roc(y, probs, classes)
        acc = float(accuracy_score(y, preds) * 100.0)
        f1m = float(f1_score(y, preds, average="macro") * 100.0)
        ll = float(log_loss(y, probs, labels=classes))
        summary_rows.append({
            "model": name,
            "accuracy_pct": round(acc, 2),
            "f1_macro_pct": round(f1m, 2),
            "roc_auc_macro": round(macro_auc, 4),
            "log_loss": round(ll, 4),
        })
        roc_entries.append({"name": name, "fpr": fpr, "tpr": tpr, "roc_auc": macro_auc})

    summary_rows.sort(key=lambda r: r["accuracy_pct"], reverse=True)
    roc_entries.sort(key=lambda r: r["roc_auc"], reverse=True)

    best_name = summary_rows[0]["model"]
    best_preds = classes[np.argmax(oof_probs[best_name], axis=1)]
    cm_raw = confusion_matrix(y, best_preds, labels=ordered_cids)
    cm_pct = cm_raw / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1) * 100.0

    plot_roc_and_cm(
        roc_entries=roc_entries,
        cm_pct=cm_pct,
        labels=ordered_labels,
        title_roc="Axe 1 — Courbes ROC (Macro OvR, 9 Postes, 5-fold CV)",
        title_cm=f"Axe 1 — Matrice de Confusion ({best_name}, %)",
        out_path=FIGURES_DIR / "eval_axe1_roc_confusion.png",
    )
    print(f"   Axe 1 terminé en {time.time() - t0:.1f}s : meilleur={best_name} Acc={summary_rows[0]['accuracy_pct']}% AUC={summary_rows[0]['roc_auc_macro']}", flush=True)
    return {
        "best_model": best_name,
        "metrics_table": summary_rows,
        "labels": ordered_labels,
        "confusion_matrix_pct": np.round(cm_pct, 1).tolist(),
        "confusion_matrix_raw": cm_raw.tolist(),
    }


def eval_axe2(df_teams_train: pd.DataFrame, style_meta: dict) -> dict:
    """
    Axe 2 : Validation supervisée 5-fold Stratified CV des 5 styles d'équipes à partir des
    statistiques collectives Per-90 agrégées (sans utiliser les 3 indices Z-score directement en entrée
    pour tester la séparabilité réelle des 5 styles depuis les stats collectives brutes !).
    """
    print("[AXE 2] Calcul ROC, Accuracy & Matrice de Confusion (5-fold Stratified CV, 5 styles d'équipes)...", flush=True)
    t0 = time.time()
    team_stat_cols = [
        "Total_Cmp_p90", "Total_Cmp%", "Long_Att_p90", "Pass Types_Crs_p90",
        "Tkl_Att 3rd_p90", "Tkl_Mid 3rd_p90", "Tkl_Def 3rd_p90",
        "Expected_npxG_p90", "Expected_xAG_p90", "SCA_SCA_p90",
        "Progression_PrgP_p90", "Progression_PrgC_p90",
        "Touches_Att 3rd_p90", "Touches_Def 3rd_p90",
        "Int__p90", "Clr__p90", "Performance_Recov_p90", "Aerial Duels_Won%",
    ]
    X = df_teams_train[team_stat_cols].fillna(df_teams_train[team_stat_cols].median()).to_numpy(dtype=float)
    y = df_teams_train["Style_ID"].to_numpy(dtype=int)
    ordered_sids = sorted(style_meta.keys(), key=lambda s: style_meta[s]["order"])
    ordered_labels = [str(style_meta[s]["short"]) for s in ordered_sids]
    classes = np.sort(np.unique(y))

    models = {
        "LogisticRegression": lambda: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=800, C=1.5, random_state=RANDOM_STATE))]),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.07, random_state=RANDOM_STATE),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=200, max_depth=14, n_jobs=1, random_state=RANDOM_STATE),
        "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=200, max_depth=14, n_jobs=1, random_state=RANDOM_STATE),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = {name: np.zeros((len(y), len(classes))) for name in models}

    for tr_i, va_i in skf.split(X, y):
        for name, factory in models.items():
            clf = factory()
            clf.fit(X[tr_i], y[tr_i])
            oof_probs[name][va_i] = clf.predict_proba(X[va_i])

    summary_rows = []
    roc_entries = []
    for name in models:
        probs = oof_probs[name]
        preds = classes[np.argmax(probs, axis=1)]
        fpr, tpr, macro_auc = compute_macro_roc(y, probs, classes)
        acc = float(accuracy_score(y, preds) * 100.0)
        f1m = float(f1_score(y, preds, average="macro") * 100.0)
        ll = float(log_loss(y, probs, labels=classes))
        summary_rows.append({
            "model": name,
            "accuracy_pct": round(acc, 2),
            "f1_macro_pct": round(f1m, 2),
            "roc_auc_macro": round(macro_auc, 4),
            "log_loss": round(ll, 4),
        })
        roc_entries.append({"name": name, "fpr": fpr, "tpr": tpr, "roc_auc": macro_auc})

    summary_rows.sort(key=lambda r: r["accuracy_pct"], reverse=True)
    roc_entries.sort(key=lambda r: r["roc_auc"], reverse=True)

    best_name = summary_rows[0]["model"]
    best_preds = classes[np.argmax(oof_probs[best_name], axis=1)]
    cm_raw = confusion_matrix(y, best_preds, labels=ordered_sids)
    cm_pct = cm_raw / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1) * 100.0

    plot_roc_and_cm(
        roc_entries=roc_entries,
        cm_pct=cm_pct,
        labels=ordered_labels,
        title_roc="Axe 2 — Courbes ROC (Macro OvR, 5 Styles d'Équipes, 5-fold CV)",
        title_cm=f"Axe 2 — Matrice de Confusion ({best_name}, %)",
        out_path=FIGURES_DIR / "eval_axe2_roc_confusion.png",
    )
    print(f"   Axe 2 terminé en {time.time() - t0:.1f}s : meilleur={best_name} Acc={summary_rows[0]['accuracy_pct']}% AUC={summary_rows[0]['roc_auc_macro']}", flush=True)
    return {
        "best_model": best_name,
        "metrics_table": summary_rows,
        "labels": ordered_labels,
        "confusion_matrix_pct": np.round(cm_pct, 1).tolist(),
        "confusion_matrix_raw": cm_raw.tolist(),
    }


def eval_axe3(df_train: pd.DataFrame, X_scaled_train: np.ndarray, df_teams_train: pd.DataFrame, fit_art: dict, style_meta: dict) -> dict:
    """
    Axe 3 : Courbes ROC, Accuracy et Matrice de Confusion des 7 méthodes Tactical Fit
    en validation stricte 5-fold GroupKFold (groupée par club).
    """
    print("[AXE 3] Calcul ROC, Accuracy & Matrice de Confusion (5-fold GroupKFold par club, 7 méthodes)...", flush=True)
    t0 = time.time()
    team_lookup = df_teams_train[["Squad", "Comp", "Season", "Style_ID"]].drop_duplicates()
    joined = df_train.merge(team_lookup, on=["Squad", "Comp", "Season"], how="left")
    y_style = joined["Style_ID"].fillna(-1).to_numpy(dtype=int)
    valid = y_style >= 0

    df_v = joined[valid].reset_index(drop=True)
    X_v = X_scaled_train[valid]
    y_v = y_style[valid]
    groups = df_v["Squad"].to_numpy()
    prob_cols = [f"Prob_C{i}" for i in range(9)]
    X_sup = np.hstack([X_v, df_v[prob_cols].to_numpy(dtype=float)])

    ordered_sids = sorted(style_meta.keys(), key=lambda s: style_meta[s]["order"])
    ordered_labels = [str(style_meta[s]["short"]) for s in ordered_sids]
    classes = np.sort(np.unique(y_v))
    n_styles = len(classes)

    w_fi = np.asarray(fit_art["feature_weights"], dtype=float)
    w_fi = w_fi / np.mean(w_fi)
    sqrt_w = np.sqrt(w_fi)

    method_names = [
        "LogisticRegression",
        "HistGradientBoosting",
        "Hybride (Kernel+HGB)",
        "RandomForest",
        "Kernel 36D (FI)",
        "k-NN Cosinus",
        "Mahalanobis",
    ]
    oof_scores = {m: np.zeros((len(y_v), n_styles)) for m in method_names}

    gkf = GroupKFold(n_splits=5)
    for tr_i, va_i in gkf.split(X_sup, y_v, groups):
        # 1. LogisticRegression
        lr = LogisticRegression(max_iter=800, C=0.5, random_state=RANDOM_STATE)
        lr.fit(X_sup[tr_i], y_v[tr_i])
        oof_scores["LogisticRegression"][va_i] = lr.predict_proba(X_sup[va_i])

        # 2. HistGradientBoosting
        hgb = HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.07, random_state=RANDOM_STATE)
        hgb.fit(X_sup[tr_i], y_v[tr_i])
        oof_scores["HistGradientBoosting"][va_i] = hgb.predict_proba(X_sup[va_i])

        # 3. RandomForest
        rf = RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=3, n_jobs=1, random_state=RANDOM_STATE)
        rf.fit(X_sup[tr_i], y_v[tr_i])
        oof_scores["RandomForest"][va_i] = rf.predict_proba(X_sup[va_i])

        # 4. Kernel 36D (FI) & k-NN Cosinus & Mahalanobis
        X_va_w = X_v[va_i] * sqrt_w
        va_w_norm = np.linalg.norm(X_va_w, axis=1, keepdims=True) + 1e-9
        va_norm = np.linalg.norm(X_v[va_i], axis=1, keepdims=True) + 1e-9

        cov = np.cov(X_v[tr_i], rowvar=False) + np.eye(X_v.shape[1]) * 0.25
        inv_cov = np.linalg.inv(cov)

        for s_idx, sid in enumerate(classes):
            sub_tr = X_v[tr_i][y_v[tr_i] == sid]
            mu = sub_tr.mean(axis=0)
            # Kernel FI
            mu_w = mu * sqrt_w
            cos_w = (X_va_w @ mu_w) / (va_w_norm[:, 0] * (np.linalg.norm(mu_w) + 1e-9))
            oof_scores["Kernel 36D (FI)"][va_i, s_idx] = 0.5 * (cos_w + 1.0)
            # k-NN Cosinus (centroïde cosinus)
            cos_u = (X_v[va_i] @ mu) / (va_norm[:, 0] * (np.linalg.norm(mu) + 1e-9))
            oof_scores["k-NN Cosinus"][va_i, s_idx] = 0.5 * (cos_u + 1.0)
            # Mahalanobis (score = exp(-d / 12))
            diff = X_v[va_i] - mu
            d_m = np.sqrt(np.maximum(np.sum((diff @ inv_cov) * diff, axis=1), 0.0))
            oof_scores["Mahalanobis"][va_i, s_idx] = np.exp(-d_m / 12.0)

        oof_scores["Hybride (Kernel+HGB)"][va_i] = (
            0.70 * oof_scores["HistGradientBoosting"][va_i] + 0.30 * oof_scores["Kernel 36D (FI)"][va_i]
        )

    summary_rows = []
    roc_entries = []
    for name in method_names:
        scores = oof_scores[name]
        preds = classes[np.argmax(scores, axis=1)]
        fpr, tpr, macro_auc = compute_macro_roc(y_v, scores, classes)
        acc = float(accuracy_score(y_v, preds) * 100.0)
        f1m = float(f1_score(y_v, preds, average="macro") * 100.0)
        summary_rows.append({
            "model": name,
            "accuracy_pct": round(acc, 2),
            "f1_macro_pct": round(f1m, 2),
            "roc_auc_macro": round(macro_auc, 4),
        })
        roc_entries.append({"name": name, "fpr": fpr, "tpr": tpr, "roc_auc": macro_auc})

    summary_rows.sort(key=lambda r: r["roc_auc_macro"], reverse=True)
    roc_entries.sort(key=lambda r: r["roc_auc"], reverse=True)

    best_name = summary_rows[0]["model"]
    best_preds = classes[np.argmax(oof_scores[best_name], axis=1)]
    cm_raw = confusion_matrix(y_v, best_preds, labels=ordered_sids)
    cm_pct = cm_raw / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1) * 100.0

    plot_roc_and_cm(
        roc_entries=roc_entries,
        cm_pct=cm_pct,
        labels=ordered_labels,
        title_roc="Axe 3 — Courbes ROC des 7 Méthodes (5-fold GroupKFold par club)",
        title_cm=f"Axe 3 — Matrice de Confusion ({best_name}, %)",
        out_path=FIGURES_DIR / "eval_axe3_roc_confusion.png",
    )
    print(f"   Axe 3 terminé en {time.time() - t0:.1f}s : meilleur={best_name} Acc={summary_rows[0]['accuracy_pct']}% AUC={summary_rows[0]['roc_auc_macro']}", flush=True)
    return {
        "best_model": best_name,
        "metrics_table": summary_rows,
        "labels": ordered_labels,
        "confusion_matrix_pct": np.round(cm_pct, 1).tolist(),
        "confusion_matrix_raw": cm_raw.tolist(),
    }


def main() -> None:
    prep_art = joblib.load(MODELS_DIR / "preprocessing_pipeline.joblib")
    gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
    team_art = joblib.load(MODELS_DIR / "kmeans_team_styles.joblib")
    fit_art = joblib.load(MODELS_DIR / "tactical_fit_engine.joblib")

    df_all = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
    X_sc_all = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
    df_teams_all = pd.read_csv(OUTPUT_DIR / "teams_clustered.csv")

    df_train = df_all[df_all["Season"] <= 2425].reset_index(drop=True)
    X_sc_train = X_sc_all[: len(df_train)]
    df_teams_train = df_teams_all[df_teams_all["Season"] <= 2425].reset_index(drop=True)

    res = {
        "axe1": eval_axe1(df_train, prep_art["pipeline"], gmm_art["role_metadata"]),
        "axe2": eval_axe2(df_teams_train, team_art["style_metadata"]),
        "axe3": eval_axe3(df_train, X_sc_train, df_teams_train, fit_art, team_art["style_metadata"]),
    }

    out_json = OUTPUT_DIR / "full_evaluation_roc_cm.json"
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SYNTHÈSE COMPLÈTE SAUVEGARDÉE ===", flush=True)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
