"""
src/data_preparation.py
Phase 1 (version affinée et corrigée) :
  - Chargement robuste du dataset brut FBref (8 saisons : 2017-2025)
  - Filtrage >= 900 minutes, exclusion des gardiens (GK), déduplication
  - Construction explicite des 36 variables tactiques Per 90 / ratios (0 double-division, 0 doublon)
  - Pipeline scikit-learn sérialisable (SimpleImputer -> QuantileWinsorizer -> StandardScaler)
  - Agrégation corrigée des 780 équipes-saisons utilisant les vrais Tkl_* 3rd_p90 (Per 90)
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    AUXILIARY_FEATURE_SPEC,
    META_COLUMNS,
    MIN_MINUTES_THRESHOLD,
    MODELS_DIR,
    OUTPUT_DIR,
    RAW_DATASET_PATH,
    TACTICAL_FEATURES,
    TACTICAL_FEATURE_SPEC,
    TACTICAL_PILLARS,
    WINSORIZE_QUANTILES,
)
from src.preprocessing import QuantileWinsorizer


def to_float_series(s: pd.Series) -> pd.Series:
    """Convertit une série (virgules décimales, espaces insécables) en float."""
    cleaned = (
        s.astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "NA": np.nan, "N/A": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def format_season_label(season_code: int) -> str:
    """Convertit un code saison FBref (ex. 2324) en libellé lisible '2023-24'."""
    s = str(int(season_code)).zfill(4)
    return f"20{s[:2]}-{s[2:]}"


def zscore_series(s: pd.Series) -> pd.Series:
    """Standardise une série pandas en Z-score."""
    std = float(s.std())
    if std < 1e-12 or np.isnan(std):
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def load_and_clean_raw(raw_path: Path = RAW_DATASET_PATH) -> tuple[pd.DataFrame, dict]:
    """Charge le CSV brut, harmonise les métadonnées, filtre >= 900 min et exclut les GK."""
    df = pd.read_csv(raw_path, sep=";", encoding="utf-8-sig", low_memory=False)
    audit: dict = {
        "n_rows_raw": int(df.shape[0]),
        "n_cols_raw": int(df.shape[1]),
        "duplicates_raw": int(df.duplicated().sum()),
    }

    df = df.drop_duplicates().reset_index(drop=True)

    rename_map = {
        "player": "Player",
        "nation_": "Nation",
        "pos_": "Pos",
        "team": "Squad",
        "league": "Comp",
        "season": "Season",
        "age_": "Age",
        "Playing Time_Min": "Min",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Nettoyage des minutes (suppression séparateurs de milliers éventuels)
    min_clean = (
        df["Min"]
        .astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["Min"] = pd.to_numeric(min_clean, errors="coerce")
    df = df.dropna(subset=["Min"])
    df = df[df["Min"] >= MIN_MINUTES_THRESHOLD].copy()
    audit["n_rows_after_min_filter"] = int(df.shape[0])

    # Exclusion stricte des gardiens de but
    is_gk = df["Pos"].astype(str).str.upper().str.strip().str.contains("GK", na=False)
    audit["goalkeepers_excluded"] = int(is_gk.sum())
    df = df[~is_gk].reset_index(drop=True)

    # Métadonnées propres
    df["Age"] = to_float_series(df["Age"])
    df["Season"] = pd.to_numeric(df["Season"], errors="coerce").astype(int)
    df["Season_Label"] = df["Season"].apply(format_season_label)
    df["90s_calc"] = df["Min"].astype(float) / 90.0

    audit["n_players_final"] = int(df.shape[0])
    audit["seasons"] = sorted(df["Season"].unique().tolist())
    audit["n_seasons"] = len(audit["seasons"])
    audit["leagues"] = df["Comp"].value_counts().to_dict()

    return df, audit


def build_tactical_features(df_clean: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, Pipeline, dict]:
    """Construit la matrice tactique de 36 variables + colonnes auxiliaires et fit le pipeline."""
    n90 = df_clean["90s_calc"].to_numpy(dtype=float)

    # Construction explicite des 36 variables tactiques (aucune double-division)
    tactical_raw: dict[str, pd.Series] = {}
    missing_before_imputation: dict[str, float] = {}

    for feat_name, (raw_col, is_rate) in TACTICAL_FEATURE_SPEC.items():
        if raw_col not in df_clean.columns:
            raise KeyError(f"Colonne source manquante dans le CSV brut : {raw_col}")
        vals = to_float_series(df_clean[raw_col])
        missing_before_imputation[feat_name] = round(float(vals.isna().mean() * 100.0), 3)
        tactical_raw[feat_name] = vals if is_rate else (vals / n90)

    X_raw_df = pd.DataFrame(tactical_raw, index=df_clean.index)[TACTICAL_FEATURES]

    # Pipeline scikit-learn reproductible : Imputation -> Winsorisation -> Z-score
    imputer = SimpleImputer(strategy="median")
    winsorizer = QuantileWinsorizer(low_q=WINSORIZE_QUANTILES[0], high_q=WINSORIZE_QUANTILES[1])
    scaler = StandardScaler()

    X_imp = imputer.fit_transform(X_raw_df)
    winsorizer.fit(X_imp)
    n_clipped = winsorizer.count_clipped(X_imp)
    X_win = winsorizer.transform(X_imp)
    X_scaled = scaler.fit_transform(X_win)

    pipeline = Pipeline(
        steps=[
            ("imputer", imputer),
            ("winsorizer", winsorizer),
            ("scaler", scaler),
        ]
    )

    # Construction des colonnes auxiliaires (contexte équipe, buts, passes décisives)
    aux_data: dict[str, pd.Series] = {}
    for aux_name, (raw_col, is_rate) in AUXILIARY_FEATURE_SPEC.items():
        if raw_col in df_clean.columns:
            vals = to_float_series(df_clean[raw_col])
            series = vals if is_rate else (vals / n90)
            aux_data[aux_name] = series.fillna(series.median())

    df_tactical = pd.concat(
        [
            df_clean[META_COLUMNS].reset_index(drop=True),
            pd.DataFrame(X_win, columns=TACTICAL_FEATURES),
            pd.DataFrame(aux_data).reset_index(drop=True),
        ],
        axis=1,
    )

    # Audit colinéarité des 36 variables
    corr = pd.DataFrame(X_win, columns=TACTICAL_FEATURES).corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs_95 = [
        (i, j, round(float(upper.loc[i, j]), 4))
        for i in upper.index
        for j in upper.columns
        if upper.loc[i, j] >= 0.95
    ]
    pairs_90 = [
        (i, j, round(float(upper.loc[i, j]), 4))
        for i in upper.index
        for j in upper.columns
        if 0.90 <= upper.loc[i, j] < 0.95
    ]

    feat_audit = {
        "n_tactical_features": len(TACTICAL_FEATURES),
        "pillars": {k: len(v) for k, v in TACTICAL_PILLARS.items()},
        "tactical_features": TACTICAL_FEATURES,
        "outliers_winsorized_cells": n_clipped,
        "missing_pct_before_imputation": {
            k: v for k, v in missing_before_imputation.items() if v > 0
        },
        "pairs_corr_ge_095": pairs_95,
        "pairs_corr_090_095": pairs_90,
        "max_pairwise_abs_corr": round(float(upper.max().max()), 4),
    }

    return df_tactical, X_scaled, pipeline, feat_audit


def build_teams_dataset(df_tactical: pd.DataFrame) -> pd.DataFrame:
    """
    Agrège les statistiques joueurs par (Squad, Comp, Season) pondérées par les minutes
    et calcule les 3 indices tactiques composites CORRIGÉS (100 % Per 90) :
      - Indice_Possession
      - Indice_Verticalite
      - Indice_Pressing_Haut (corrigé avec Tkl_Att/Mid/Def 3rd_p90)
    """
    group_cols = ["Squad", "Comp", "Season", "Season_Label"]
    team_metric_cols = [
        # Colonnes cœurs des 3 indices (toutes en Per 90 ou %)
        "Total_Cmp_p90",
        "Total_Cmp%",
        "Touches_Touches_p90",
        "Long_Att_p90",
        "Pass Types_Crs_p90",
        "Tkl_Att 3rd_p90",
        "Tkl_Mid 3rd_p90",
        "Tkl_Def 3rd_p90",
        # Colonnes tactiques enrichies (utiles en Phase 5 + Tactical Fit)
        "Expected_npxG_p90",
        "Expected_xAG_p90",
        "SCA_SCA_p90",
        "Progression_PrgP_p90",
        "Progression_PrgC_p90",
        "Touches_Att 3rd_p90",
        "Touches_Def 3rd_p90",
        "Take-Ons_Att_p90",
        "Int__p90",
        "Clr__p90",
        "Performance_Recov_p90",
        "Aerial Duels_Won%",
    ]

    work = df_tactical[group_cols + ["Min"] + team_metric_cols].copy()
    w = work["Min"].to_numpy(dtype=float)
    work["_w"] = w
    for col in team_metric_cols:
        work[f"_w_{col}"] = work[col].to_numpy(dtype=float) * w

    agg_spec: dict[str, object] = {"_w": ["count", "sum"]}
    for col in team_metric_cols:
        agg_spec[f"_w_{col}"] = "sum"

    grouped = work.groupby(group_cols, as_index=False).agg(agg_spec)
    flat_cols = []
    for c in grouped.columns:
        if isinstance(c, tuple):
            if c[1] == "":
                flat_cols.append(c[0])
            elif c[0] == "_w" and c[1] == "count":
                flat_cols.append("N_Players")
            elif c[0] == "_w" and c[1] == "sum":
                flat_cols.append("Total_Min")
            else:
                flat_cols.append(c[0])
        else:
            flat_cols.append(c)
    grouped.columns = flat_cols

    team_df = grouped[group_cols + ["N_Players", "Total_Min"]].copy()
    for col in team_metric_cols:
        team_df[col] = grouped[f"_w_{col}"] / (team_df["Total_Min"] + 1e-9)

    # 1) Indice de Possession (volume de passes + précision + volume de touches)
    pos_raw = (
        0.45 * zscore_series(team_df["Total_Cmp_p90"])
        + 0.30 * zscore_series(team_df["Total_Cmp%"])
        + 0.25 * zscore_series(team_df["Touches_Touches_p90"])
    )

    # 2) Indice de Verticalité / Jeu Direct (part de jeu long + volume jeu long + centres)
    long_share = team_df["Long_Att_p90"] / (team_df["Total_Cmp_p90"] + 1e-6)
    team_df["Long_Share"] = long_share
    vert_raw = (
        0.55 * zscore_series(long_share)
        + 0.25 * zscore_series(team_df["Long_Att_p90"])
        + 0.20 * zscore_series(team_df["Pass Types_Crs_p90"])
    )

    # 3) Indice de Pressing Haut — CORRIGÉ EN VRAIS PER 90 (Tkl_* 3rd_p90)
    total_tkl_p90 = (
        team_df["Tkl_Att 3rd_p90"]
        + team_df["Tkl_Mid 3rd_p90"]
        + team_df["Tkl_Def 3rd_p90"]
        + 1e-6
    )
    high_press_ratio = (
        team_df["Tkl_Att 3rd_p90"] + 0.5 * team_df["Tkl_Mid 3rd_p90"]
    ) / total_tkl_p90
    team_df["High_Press_Ratio"] = high_press_ratio
    press_raw = (
        0.55 * zscore_series(team_df["Tkl_Att 3rd_p90"])
        + 0.30 * zscore_series(high_press_ratio)
        + 0.15 * zscore_series(team_df["Tkl_Mid 3rd_p90"])
    )

    team_df["Indice_Possession"] = zscore_series(pos_raw)
    team_df["Indice_Verticalite"] = zscore_series(vert_raw)
    team_df["Indice_Pressing_Haut"] = zscore_series(press_raw)

    # Scores normalisés [0, 100] pour lisibilité métier & graphiques
    for col in ("Indice_Possession", "Indice_Verticalite", "Indice_Pressing_Haut"):
        c_min, c_max = float(team_df[col].min()), float(team_df[col].max())
        team_df[f"{col}_100"] = 100.0 * (team_df[col] - c_min) / max(c_max - c_min, 1e-9)

    return team_df.sort_values(["Season", "Comp", "Squad"]).reset_index(drop=True)


def run_phase1() -> None:
    """Exécute la Phase 1 complète, vérifie toutes les assertions et sauvegarde les artefacts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df_clean, raw_audit = load_and_clean_raw()
    df_tactical, X_scaled, pipeline, feat_audit = build_tactical_features(df_clean)
    df_teams = build_teams_dataset(df_tactical)

    # Assertions strictes de qualité
    assert X_scaled.shape == (len(df_tactical), len(TACTICAL_FEATURES))
    assert not np.isnan(X_scaled).any(), "NaN détecté dans X_tactical_scaled !"
    assert not np.isinf(X_scaled).any(), "Infini détecté dans X_tactical_scaled !"
    assert np.allclose(X_scaled.mean(axis=0), 0.0, atol=1e-6), "Moyenne != 0 !"
    assert np.allclose(X_scaled.std(axis=0), 1.0, atol=1e-6), "Écart-type != 1 !"
    assert not df_teams[["Indice_Possession", "Indice_Verticalite", "Indice_Pressing_Haut"]].isna().any().any()

    # Sauvegardes propres
    df_tactical.to_csv(OUTPUT_DIR / "players_tactical.csv", index=False)
    np.save(OUTPUT_DIR / "X_tactical_scaled.npy", X_scaled)
    df_teams.to_csv(OUTPUT_DIR / "teams_prepared.csv", index=False)

    # Artefact de prétraitement prêt pour entraînement + inférence temps réel FastAPI
    medians = df_tactical[TACTICAL_FEATURES].median().to_dict()
    p05 = df_tactical[TACTICAL_FEATURES].quantile(0.05).to_dict()
    p95 = df_tactical[TACTICAL_FEATURES].quantile(0.95).to_dict()
    joblib.dump(
        {
            "pipeline": pipeline,
            "tactical_features": TACTICAL_FEATURES,
            "tactical_pillars": TACTICAL_PILLARS,
            "feature_medians": medians,
            "feature_p05": p05,
            "feature_p95": p95,
        },
        MODELS_DIR / "preprocessing_pipeline.joblib",
    )

    full_audit = {
        **raw_audit,
        **feat_audit,
        "n_teams_seasons": int(len(df_teams)),
        "team_indices_check": {
            "tkl_att_3rd_p90_mean": round(float(df_teams["Tkl_Att 3rd_p90"].mean()), 4),
            "tkl_mid_3rd_p90_mean": round(float(df_teams["Tkl_Mid 3rd_p90"].mean()), 4),
            "tkl_def_3rd_p90_mean": round(float(df_teams["Tkl_Def 3rd_p90"].mean()), 4),
            "pressing_by_league_mean": df_teams.groupby("Comp")["Indice_Pressing_Haut"]
            .mean()
            .round(3)
            .to_dict(),
            "ligue1_1920_pressing_mean": round(
                float(
                    df_teams[
                        (df_teams["Comp"] == "FRA-Ligue 1") & (df_teams["Season"] == 1920)
                    ]["Indice_Pressing_Haut"].mean()
                ),
                3,
            ),
        },
    }
    with open(OUTPUT_DIR / "audit_phase1_tactical.json", "w", encoding="utf-8") as f:
        json.dump(full_audit, f, indent=2, ensure_ascii=False)

    print("=== PHASE 1 TERMINÉE ET VÉRIFIÉE ===")
    print(f"Joueurs-saisons retenus   : {len(df_tactical)} (8 saisons : {raw_audit['seasons'][0]} -> {raw_audit['seasons'][-1]})")
    print(f"Matrice X_tactical_scaled : {X_scaled.shape} | mean={X_scaled.mean():.2e} | std={X_scaled.std():.4f}")
    print(f"Cellules winsorisées      : {feat_audit['outliers_winsorized_cells']} (0.5% - 99.5%)")
    print(f"Paires |r| >= 0.95        : {len(feat_audit['pairs_corr_ge_095'])} | Max |r| = {feat_audit['max_pairwise_abs_corr']}")
    print(f"Équipes-saisons générées  : {len(df_teams)} (avec Tkl_* 3rd_p90 corrigés)")
    print(f"Moyenne Pressing Ligue 1 19-20 (COVID) : {full_audit['team_indices_check']['ligue1_1920_pressing_mean']:+.3f} (avant correction : -0.702)")
    print("\nTop 5 Équipes par Indice de Possession (2017-2025) :")
    print(
        df_teams.nlargest(5, "Indice_Possession")[
            ["Squad", "Season_Label", "Comp", "Indice_Possession", "Indice_Pressing_Haut", "Indice_Verticalite"]
        ].to_string(index=False)
    )
    print("\nTop 5 Équipes par Indice de Pressing Haut corrigé (2017-2025) :")
    print(
        df_teams.nlargest(5, "Indice_Pressing_Haut")[
            ["Squad", "Season_Label", "Comp", "Indice_Pressing_Haut", "Tkl_Att 3rd_p90", "High_Press_Ratio"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run_phase1()
