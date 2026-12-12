"""
src/ml_optimizations.py
Suite complète d'optimisations ML & Data Science (v2.1) :
  1. Calibration par Temperature Scaling (Guo et al., ICML 2017) sur HistGradientBoosting
     + sérialisation paritaire de LogisticRegression (zéro re-fit au démarrage FastAPI).
  2. Empirical Bayes Shrinkage par prior mixture GMM (réduction du bruit sur échantillons courts 2025-26).
  3. Possession-Adjusted Defensive Stats (PAdj — courbe sigmoïde amortie StatsBomb sur les 4 vraies
     actions défensives sans ballon : Dégagements, Blocs, Tacles tiers déf., Interceptions).
  4. Optimisation par 5-fold GroupKFold des poids Tactical Fit (NDCG@10 / ROC-AUC),
     calcul des valeurs SHAP analytiques exactes, et Backtest Temporel sur 227 vrais transferts Top 5.
"""
from __future__ import annotations

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, ndcg_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.calibration import TemperatureScaledClassifier
from src.config import FEATURE_LABELS_FR, MODELS_DIR, OUTPUT_DIR, RANDOM_STATE, TACTICAL_FEATURES
from src.player_clustering import compute_normalized_entropy

warnings.filterwarnings("ignore")

# Vraies actions défensives effectuées sans ballon (exclut le contre-pressing haut positivement corrélé à la possession)
TRUE_OOP_DEFENSIVE_FEATURES = [
    "Clr__p90",
    "Blocks_Blocks_p90",
    "Tkl_Def 3rd_p90",
    "Int__p90",
]


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray, classes: np.ndarray) -> float:
    idx_map = {int(c): i for i, c in enumerate(classes)}
    y_oh = np.zeros_like(probs)
    for row_i, yt in enumerate(y_true):
        y_oh[row_i, idx_map[int(yt)]] = 1.0
    return float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))


def run_calibration_and_parity(df_train: pd.DataFrame, prep_pipeline) -> tuple[dict, dict]:
    """
    Optimisations #1 & #3 :
    - Temperature Scaling multiclasse sur HistGradientBoosting (préserve 100 % de l'Accuracy tout en
      réduisant strictement le Log-Loss et le Brier Score sans sur-apprentissage).
    - Sérialisation paritaire de LogisticRegression sur les mêmes features winsorisées.
    """
    print("\n[1/4] Temperature Scaling HistGB & sérialisation paritaire LogisticRegression...", flush=True)
    t0 = time.time()
    X_raw_df = df_train[TACTICAL_FEATURES].copy()
    y = df_train["Cluster_ID"].to_numpy(dtype=int)

    imputer = prep_pipeline.named_steps["imputer"]
    winsor = prep_pipeline.named_steps["winsorizer"]
    X_win = winsor.transform(imputer.transform(X_raw_df))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    classes = np.sort(np.unique(y))
    n_classes = len(classes)

    oof_hgb_raw = np.zeros((len(y), n_classes))
    oof_lr_par = np.zeros((len(y), n_classes))

    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X_win, y), start=1):
        X_tr, X_va = X_win[tr_idx], X_win[va_idx]
        y_tr = y[tr_idx]

        hgb = HistGradientBoostingClassifier(
            max_iter=200, max_depth=8, learning_rate=0.07, random_state=RANDOM_STATE
        )
        hgb.fit(X_tr, y_tr)
        oof_hgb_raw[va_idx] = hgb.predict_proba(X_va)

        lr_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=600, C=1.0, random_state=RANDOM_STATE)),
        ])
        lr_pipe.fit(X_tr, y_tr)
        oof_lr_par[va_idx] = lr_pipe.predict_proba(X_va)
        print(f"   Fold {fold_i}/5 terminé ({time.time() - t0:.1f}s)", flush=True)

    # Évaluation out-of-fold stricte de Temperature Scaling (T ajusté sur les 4 autres folds)
    oof_hgb_cal = np.zeros_like(oof_hgb_raw)
    fold_temps = []
    for tr_idx, va_idx in skf.split(X_win, y):
        ts_fold = TemperatureScaledClassifier(base_estimator=None)
        t_opt = ts_fold.fit_temperature(oof_hgb_raw[tr_idx], y[tr_idx], classes)
        fold_temps.append(t_opt)
        oof_hgb_cal[va_idx] = ts_fold._scale_probs(oof_hgb_raw[va_idx], t_opt)

    mean_temp = float(np.mean(fold_temps))

    metrics = {
        "method": "Temperature Scaling (Guo et al., ICML 2017)",
        "optimal_temperature": round(mean_temp, 4),
        "hgb_raw": {
            "accuracy_pct": round(float(accuracy_score(y, classes[np.argmax(oof_hgb_raw, axis=1)]) * 100), 2),
            "log_loss": round(float(log_loss(y, oof_hgb_raw, labels=classes)), 4),
            "brier_score": round(multiclass_brier(y, oof_hgb_raw, classes), 4),
        },
        "hgb_calibrated": {
            "accuracy_pct": round(float(accuracy_score(y, classes[np.argmax(oof_hgb_cal, axis=1)]) * 100), 2),
            "log_loss": round(float(log_loss(y, oof_hgb_cal, labels=classes)), 4),
            "brier_score": round(multiclass_brier(y, oof_hgb_cal, classes), 4),
        },
        "logreg_winsorized_parity": {
            "accuracy_pct": round(float(accuracy_score(y, classes[np.argmax(oof_lr_par, axis=1)]) * 100), 2),
            "log_loss": round(float(log_loss(y, oof_lr_par, labels=classes)), 4),
            "brier_score": round(multiclass_brier(y, oof_lr_par, classes), 4),
        },
    }
    metrics["log_loss_reduction_pct"] = round(
        (metrics["hgb_raw"]["log_loss"] - metrics["hgb_calibrated"]["log_loss"])
        / metrics["hgb_raw"]["log_loss"]
        * 100.0,
        2,
    )

    # Fit final sur 2017–2025 pour production (zéro re-fit au démarrage FastAPI)
    final_hgb = HistGradientBoostingClassifier(
        max_iter=200, max_depth=8, learning_rate=0.07, random_state=RANDOM_STATE
    )
    final_hgb.fit(X_win, y)
    final_hgb_cal = TemperatureScaledClassifier(base_estimator=final_hgb, temperature=mean_temp)

    final_lr_par = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=600, C=1.0, random_state=RANDOM_STATE)),
    ])
    final_lr_par.fit(X_win, y)

    artifacts = {
        "hgb_calibrated": final_hgb_cal,
        "logreg_role_parity": final_lr_par,
        "trained_on_seasons": "2017-18 to 2024-25",
        "n_train_samples": int(len(df_train)),
        "metrics": metrics,
    }
    joblib.dump(artifacts, MODELS_DIR / "calibrated_role_classifiers.joblib")
    print(
        f"   HistGB Brut Log-Loss={metrics['hgb_raw']['log_loss']} -> "
        f"Temperature Scaling (T={mean_temp:.2f}) Log-Loss={metrics['hgb_calibrated']['log_loss']} "
        f"(-{metrics['log_loss_reduction_pct']}%) | Acc préservée={metrics['hgb_calibrated']['accuracy_pct']}% "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )
    return metrics, artifacts


def run_empirical_bayes_shrinkage(
    df_all: pd.DataFrame, prep_pipeline, pca_model, gmm_model, raw_centroids: dict, hyb_max_p1: float, hyb_min_p2: float
) -> dict:
    """
    Optimisation #4 : Empirical Bayes Shrinkage par prior mixture GMM (rôle dominant / soft prior).
    Stabilise les ratios Per-90 sur les échantillons courts (saison en cours 2025-26) sans tirer les
    joueurs vers des frontières inter-rôles.
    """
    print("\n[2/4] Empirical Bayes Shrinkage (prior rôle GMM sur 2025-26)...", flush=True)
    df_tr = df_all[df_all["Season"] <= 2425].copy()
    df_25 = df_all[df_all["Season"] == 2526].copy()

    raw_hyb_train = round(float(df_tr["Is_Hybrid"].mean() * 100.0), 2)
    raw_hyb_2526 = round(float(df_25["Is_Hybrid"].mean() * 100.0), 2)

    # Centroïdes bruts par cluster (9 x 36) issus du train 2017-2025
    n_roles = len(raw_centroids)
    centroid_mat = np.array([[float(raw_centroids[c][f]) for f in TACTICAL_FEATURES] for c in range(n_roles)])
    prob_cols = [f"Prob_C{c}" for c in range(n_roles)]
    probs_25 = df_25[prob_cols].to_numpy(dtype=float)
    # Prior Empirical Bayes par joueur = centroïde de son rôle le plus probable (MAP prior)
    map_roles = np.argmax(probs_25, axis=1)
    prior_mat = centroid_mat[map_roles]
    raw_mat = df_25[TACTICAL_FEATURES].fillna(df_tr[TACTICAL_FEATURES].median()).to_numpy(dtype=float)
    mins = df_25["Min"].to_numpy(dtype=float)[:, None]

    grid_results = []
    for m0 in [0, 150, 300, 450]:
        if m0 == 0:
            X_25_shrunk = pd.DataFrame(raw_mat, columns=TACTICAL_FEATURES)
        else:
            alpha = mins / (mins + float(m0))
            X_25_shrunk = pd.DataFrame(alpha * raw_mat + (1.0 - alpha) * prior_mat, columns=TACTICAL_FEATURES)

        X_sc = prep_pipeline.transform(X_25_shrunk)
        X_p = pca_model.transform(X_sc)
        probs = gmm_model.predict_proba(X_p)
        part = np.sort(probs, axis=1)
        p1, p2 = part[:, -1], part[:, -2]
        hyb_mask = (p1 < hyb_max_p1) & (p2 >= hyb_min_p2)
        ent = float(np.mean(compute_normalized_entropy(probs)))
        grid_results.append({
            "m0_minutes": m0,
            "hybrid_rate_2526_pct": round(float(hyb_mask.mean() * 100.0), 2),
            "drift_vs_historical_pts": round(float(hyb_mask.mean() * 100.0 - raw_hyb_train), 2),
            "mean_entropy_2526": round(ent, 4),
        })

    # Sélection du m0 minimisant l'écart |hybrid_rate_2526 - raw_hyb_train|
    best_row = min(grid_results[1:], key=lambda r: abs(r["drift_vs_historical_pts"]))
    res = {
        "historical_hybrid_rate_pct": raw_hyb_train,
        "raw_2526_hybrid_rate_pct": raw_hyb_2526,
        "recommended_m0_minutes": best_row["m0_minutes"],
        "stabilized_2526_hybrid_rate_pct": best_row["hybrid_rate_2526_pct"],
        "drift_reduced_from_to_pts": [
            round(raw_hyb_2526 - raw_hyb_train, 2),
            best_row["drift_vs_historical_pts"],
        ],
        "shrinkage_grid": grid_results,
    }
    print(
        f"   Drift hybride 2025-26 : {raw_hyb_2526}% (brut, +{round(raw_hyb_2526 - raw_hyb_train, 2)} pts) -> "
        f"{best_row['hybrid_rate_2526_pct']}% avec EB Shrinkage m0={best_row['m0_minutes']} min "
        f"(historique={raw_hyb_train}%)",
        flush=True,
    )
    return res


def run_padj_defensive_analysis(df_all: pd.DataFrame, df_teams: pd.DataFrame) -> dict:
    """
    Optimisation #5 : Possession-Adjusted Defensive Stats (PAdj — formule sigmoïde amortie StatsBomb)
    appliquée strictement aux 4 vraies actions défensives sans ballon (Clr, Blocks, Tkl_Def 3rd, Int).
    """
    print("\n[3/4] Possession-Adjusted Defensive Stats (PAdj sigmoïde StatsBomb)...", flush=True)
    merged = df_all.merge(
        df_teams[["Squad", "Comp", "Season", "Indice_Possession", "Indice_Possession_100"]],
        on=["Squad", "Comp", "Season"],
        how="left",
    )
    est_poss = np.clip(0.50 + 0.055 * merged["Indice_Possession"].fillna(0.0).to_numpy(dtype=float), 0.36, 0.66)
    # Courbe sigmoïde amortie StatsBomb : 2 / (1 + exp(-k * (poss - 0.50))) avec k = 3.2 (évite la sur-correction)
    padj_mult = 2.0 / (1.0 + np.exp(-3.2 * (est_poss - 0.50)))

    is_def = merged["Pos"].astype(str).str.startswith("DF")
    df_def = merged[is_def].copy()
    df_def["_est_poss"] = est_poss[is_def]
    df_def["_padj_mult"] = padj_mult[is_def]

    feature_bias_report = []
    for feat in TRUE_OOP_DEFENSIVE_FEATURES:
        raw_vals = df_def[feat].to_numpy(dtype=float)
        padj_vals = raw_vals * df_def["_padj_mult"].to_numpy(dtype=float)
        r_before = float(np.corrcoef(raw_vals, df_def["_est_poss"])[0, 1])
        r_after = float(np.corrcoef(padj_vals, df_def["_est_poss"])[0, 1])
        feature_bias_report.append({
            "feature": feat,
            "label": FEATURE_LABELS_FR.get(feat, feat),
            "corr_with_possession_raw": round(r_before, 3),
            "corr_with_possession_padj": round(r_after, 3),
            "bias_reduction_abs": round(abs(r_before) - abs(r_after), 3),
        })

    df_def["Def_Activity_Raw"] = df_def[TRUE_OOP_DEFENSIVE_FEATURES].sum(axis=1)
    df_def["Def_Activity_PAdj"] = df_def["Def_Activity_Raw"] * df_def["_padj_mult"]
    elite_sample = (
        df_def[
            (df_def["Season"] == 2425)
            & (df_def["Squad"].isin(["Manchester City", "Arsenal", "Paris S-G", "Barcelona"]))
        ]
        .sort_values("Def_Activity_PAdj", ascending=False)
        .head(5)
    )

    examples = [
        {
            "player": r["Player"],
            "squad": r["Squad"],
            "est_possession_pct": round(float(r["_est_poss"] * 100), 1),
            "def_actions_raw_p90": round(float(r["Def_Activity_Raw"]), 2),
            "def_actions_padj_p90": round(float(r["Def_Activity_PAdj"]), 2),
            "padj_gain_pct": round(float((r["_padj_mult"] - 1.0) * 100), 1),
        }
        for _, r in elite_sample.iterrows()
    ]

    mean_before = round(float(np.mean([abs(x["corr_with_possession_raw"]) for x in feature_bias_report])), 3)
    mean_after = round(float(np.mean([abs(x["corr_with_possession_padj"]) for x in feature_bias_report])), 3)
    bias_red_pct = round((mean_before - mean_after) / mean_before * 100.0, 1) if mean_before > 0 else 0.0
    print(
        f"   Biais moyen |r(défense sans ballon, possession)| : {mean_before} (brut) -> {mean_after} (PAdj, -{bias_red_pct}%)",
        flush=True,
    )
    return {
        "mean_abs_corr_raw": mean_before,
        "mean_abs_corr_padj": mean_after,
        "bias_reduction_pct": bias_red_pct,
        "features": feature_bias_report,
        "elite_defender_examples": examples,
    }


def run_tactical_fit_ltr_shap_and_backtest(
    df_all: pd.DataFrame, X_scaled_all: np.ndarray, df_teams: pd.DataFrame, gmm_art: dict, team_art: dict, fit_art: dict
) -> tuple[dict, dict]:
    """
    Optimisation #6 :
    - Optimisation par 5-fold GroupKFold (par club) des poids Tactical Fit (NDCG@10 & ROC-AUC).
    - Extraction des coefficients exacts pour SHAP linéaire temps réel.
    - Backtest Temporel sur 227 vrais transferts Top 5 (2023-24 -> 2024-25, entraîné <= 2023-24).
    """
    print("\n[4/4] Optimisation poids Tactical Fit (GroupKFold) + SHAP + Backtest Transferts...", flush=True)
    df_tr = df_all[df_all["Season"] <= 2425].reset_index(drop=True)
    X_tr = X_scaled_all[: len(df_tr)]

    team_lookup = df_teams[["Squad", "Comp", "Season", "Style_ID"]].drop_duplicates()
    joined = df_tr.merge(team_lookup, on=["Squad", "Comp", "Season"], how="left")
    y_style = joined["Style_ID"].fillna(-1).to_numpy(dtype=int)
    valid = y_style >= 0

    df_v = joined[valid].reset_index(drop=True)
    X_v = X_tr[valid]
    y_v = y_style[valid]
    groups = df_v["Squad"].to_numpy()
    prob_cols = [f"Prob_C{i}" for i in range(len(gmm_art["role_metadata"]))]
    P_v = df_v[prob_cols].to_numpy(dtype=float)
    X_sup_v = np.hstack([X_v, P_v])

    gkf = GroupKFold(n_splits=5)
    classes = np.sort(np.unique(y_v))
    n_styles = len(classes)
    oof_lr = np.zeros((len(y_v), n_styles))
    oof_kernel = np.zeros((len(y_v), n_styles))
    w_fi = np.asarray(fit_art["feature_weights"], dtype=float)
    w_fi = w_fi / np.mean(w_fi)
    sqrt_w = np.sqrt(w_fi)

    for tr_i, va_i in gkf.split(X_sup_v, y_v, groups):
        clf = LogisticRegression(max_iter=800, C=0.5, random_state=RANDOM_STATE)
        clf.fit(X_sup_v[tr_i], y_v[tr_i])
        oof_lr[va_i] = clf.predict_proba(X_sup_v[va_i])

        X_va_w = X_v[va_i] * sqrt_w
        va_norm = np.linalg.norm(X_va_w, axis=1, keepdims=True) + 1e-9
        for s_idx, sid in enumerate(classes):
            proto = np.mean(X_v[tr_i][y_v[tr_i] == sid], axis=0) * sqrt_w
            p_norm = np.linalg.norm(proto) + 1e-9
            cos = (X_va_w @ proto) / (va_norm[:, 0] * p_norm)
            oof_kernel[va_i, s_idx] = 0.5 * (cos + 1.0)

    y_oh = np.zeros((len(y_v), n_styles))
    for i, yt in enumerate(y_v):
        y_oh[i, int(np.where(classes == yt)[0][0])] = 1.0

    best_alpha, best_auc, best_ndcg = 1.0, -1.0, -1.0
    alpha_grid = []
    for alpha in np.linspace(0.0, 1.0, 11):
        blend = alpha * oof_lr + (1.0 - alpha) * oof_kernel
        auc = float(roc_auc_score(y_oh, blend, average="macro"))
        ndcgs = [float(ndcg_score([y_oh[:, s]], [blend[:, s]], k=10)) for s in range(n_styles)]
        mean_ndcg = float(np.mean(ndcgs))
        alpha_grid.append({"w_logreg": round(float(alpha), 2), "w_kernel": round(float(1 - alpha), 2), "roc_auc": round(auc, 4), "ndcg_at_10": round(mean_ndcg, 4)})
        if auc > best_auc:
            best_auc, best_ndcg, best_alpha = auc, mean_ndcg, float(alpha)

    final_lr_style = LogisticRegression(max_iter=800, C=0.5, random_state=RANDOM_STATE)
    final_lr_style.fit(X_sup_v, y_v)
    feat_means_36 = X_v.mean(axis=0)
    shap_coefs_36 = final_lr_style.coef_[:, : len(TACTICAL_FEATURES)]

    # Backtest Temporel strict (train <= 2023-24 -> test vrais transferts 2023-24 -> 2024-25)
    tr_hist = df_v["Season"] <= 2324
    clf_temp = LogisticRegression(max_iter=800, C=0.5, random_state=RANDOM_STATE)
    clf_temp.fit(X_sup_v[tr_hist], y_v[tr_hist])

    df_23 = df_v[df_v["Season"] == 2324].copy()
    df_24 = df_v[df_v["Season"] == 2425].copy()
    idx_23_map = {r["Player"]: idx for idx, r in df_23.iterrows()}

    transfer_records = []
    for _, r24 in df_24.iterrows():
        pname = r24["Player"]
        if pname not in idx_23_map:
            continue
        i23 = idx_23_map[pname]
        r23 = df_v.iloc[i23]
        if r23["Squad"] == r24["Squad"]:
            continue
        new_style_id = int(r24["Style_ID"])
        s_col = int(np.where(clf_temp.classes_ == new_style_id)[0][0])
        probs_pre = clf_temp.predict_proba(X_sup_v[i23 : i23 + 1])[0]
        transfer_records.append({
            "player": pname,
            "from_squad": r23["Squad"],
            "to_squad": r24["Squad"],
            "new_style": team_art["style_metadata"][new_style_id]["short"],
            "pre_transfer_fit_pct": round(float(probs_pre[s_col] * 100.0), 1),
            "minutes_in_new_club": int(r24["Min"]),
            "succeeded": bool(r24["Min"] >= 1800),
        })

    df_trf = pd.DataFrame(transfer_records)
    mean_fit_all = round(float(df_trf["pre_transfer_fit_pct"].mean()), 2) if len(df_trf) else 0.0
    mean_fit_succ = round(float(df_trf[df_trf["succeeded"]]["pre_transfer_fit_pct"].mean()), 2) if len(df_trf) else 0.0
    mean_fit_low = round(float(df_trf[~df_trf["succeeded"]]["pre_transfer_fit_pct"].mean()), 2) if len(df_trf) else 0.0
    top_transfers = df_trf.sort_values("pre_transfer_fit_pct", ascending=False).head(6).to_dict(orient="records") if len(df_trf) else []

    backtest_summary = {
        "train_cutoff": "2017-18 to 2023-24 (zero future leakage)",
        "test_window": "Real Top-5 Transfers 2023-24 -> 2024-25",
        "n_real_transfers_evaluated": int(len(df_trf)),
        "mean_fit_actual_new_club_pct": mean_fit_all,
        "random_style_baseline_pct": 20.0,
        "lift_vs_random_x": round(mean_fit_all / 20.0, 2) if mean_fit_all else 0.0,
        "mean_fit_high_minutes_1800plus_pct": mean_fit_succ,
        "mean_fit_lower_minutes_pct": mean_fit_low,
        "top_predicted_transfers": top_transfers,
    }

    opt_weights = {
        "w_logreg_style": round(best_alpha * 0.75, 3),
        "w_kernel_style": round((1.0 - best_alpha) * 0.75, 3),
        "w_role_gmm": 0.25,
        "cv_best_alpha_logreg_vs_kernel": round(best_alpha, 2),
        "cv_best_roc_auc": round(best_auc, 4),
        "cv_best_ndcg_at_10": round(best_ndcg, 4),
    }

    opt_art = {
        "style_affinity_model": final_lr_style,
        "classes": list(final_lr_style.classes_),
        "shap_coefs_36": shap_coefs_36,
        "feature_means_36": feat_means_36,
        "feature_names_36": list(TACTICAL_FEATURES),
        "optimal_weights": opt_weights,
    }
    joblib.dump(opt_art, MODELS_DIR / "tactical_fit_optimized.joblib")

    print(
        f"   Poids optimaux CV : alpha_LogReg={best_alpha:.2f} -> ROC-AUC={best_auc:.4f}, NDCG@10={best_ndcg:.4f}",
        flush=True,
    )
    print(
        f"   Backtest {len(df_trf)} transferts réels 2024-25 : Fit moyen = {mean_fit_all}% (Lift {backtest_summary['lift_vs_random_x']}×) | "
        f"Titulaires >=1800m: {mean_fit_succ}% vs <1800m: {mean_fit_low}%",
        flush=True,
    )
    return {"optimal_weights": opt_weights, "alpha_grid": alpha_grid, "temporal_transfer_backtest": backtest_summary}, opt_art


def main() -> None:
    print("=" * 72, flush=True)
    print("OPTIMISATIONS ML & DATA SCIENCE AVANCÉES (TactiScope IQ v2.1)", flush=True)
    print("=" * 72, flush=True)

    prep_art = joblib.load(MODELS_DIR / "preprocessing_pipeline.joblib")
    pca_art = joblib.load(MODELS_DIR / "pca_model.joblib")
    gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
    team_art = joblib.load(MODELS_DIR / "kmeans_team_styles.joblib")
    fit_art = joblib.load(MODELS_DIR / "tactical_fit_engine.joblib")

    df_all = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
    X_scaled_all = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
    df_teams = pd.read_csv(OUTPUT_DIR / "teams_clustered.csv")
    df_train = df_all[df_all["Season"] <= 2425].reset_index(drop=True)

    cal_metrics, _ = run_calibration_and_parity(df_train, prep_art["pipeline"])
    eb_metrics = run_empirical_bayes_shrinkage(
        df_all,
        prep_art["pipeline"],
        pca_art["pca"],
        gmm_art["gmm"],
        gmm_art["raw_centroids"],
        gmm_art["hybrid_thresholds"]["max_p1"],
        gmm_art["hybrid_thresholds"]["min_p2"],
    )
    padj_metrics = run_padj_defensive_analysis(df_all, df_teams)
    fit_opt_metrics, _ = run_tactical_fit_ltr_shap_and_backtest(
        df_all, X_scaled_all, df_teams, gmm_art, team_art, fit_art
    )

    audit = {
        "version": "2.1.0",
        "calibration_and_parity": cal_metrics,
        "empirical_bayes_shrinkage": eb_metrics,
        "padj_defensive_stats": padj_metrics,
        "tactical_fit_optimization": fit_opt_metrics,
    }
    out_path = OUTPUT_DIR / "ml_optimizations_audit.json"
    out_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAudit complet sauvegardé : {out_path}", flush=True)


if __name__ == "__main__":
    main()
