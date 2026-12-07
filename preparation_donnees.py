"""
preparation_donnees.py
Pipeline complet de préparation et d'ingénierie des données (A à Z)
Projet : Analyse Tactique en Football par Machine Learning (FBref 2017-2024)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# =============================================================================
# 0. CONFIGURATION DES PARAMÈTRES
# =============================================================================
MIN_MINUTES_THRESHOLD = 900
WINSORIZE_QUANTILES = (0.005, 0.995)  # 0.5% et 99.5%

ID_COLUMNS = [
    "Player", "player", "Nation", "nation_", "Pos", "pos_",
    "Squad", "team", "Comp", "league", "Season", "season",
    "Age", "age_", "Born", "born_", "Rk", "rk"
]

# Mots-clés des colonnes qui sont déjà des ratios ou pourcentages (non divisées par 90s)
RATIO_KEYWORDS = ("pct", "%", "p90", "/90", "per90", "ratio", "dist_avg")


# =============================================================================
# ÉTAPE 1 : CHARGEMENT ROBUSTE ET HARMONISATION DES COLONNES FBREF
# =============================================================================
def to_float_series(s: pd.Series, default: float | None = None) -> pd.Series:
    """Convertit proprement une série (y compris avec virgules décimales '71,1') en float."""
    cleaned = (
        s.astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.strip()
    )
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NA": np.nan, "N/A": np.nan})
    num = pd.to_numeric(cleaned, errors="coerce")
    return num.fillna(default) if default is not None else num


def load_csv_robust(filepath: str) -> pd.DataFrame:
    """Détecte automatiquement l'encodage et le séparateur (';', ',' ou '\\t')."""
    for encoding in ("utf-8-sig", "utf-8", "latin1"):
        try:
            with open(filepath, "r", encoding=encoding) as f:
                sample_lines = [line for line in (f.readline() for _ in range(20)) if line.strip()]
            break
        except UnicodeDecodeError:
            continue
    else:
        encoding = "latin1"
        sample_lines = []

    best_sep = ","
    best_score = -1.0
    for sep in (";", ",", "\t"):
        counts = [len(next(csv.reader([line], delimiter=sep))) for line in sample_lines]
        if not counts:
            continue
        n_cols = counts[0]
        consistent_ratio = sum(c == n_cols for c in counts) / len(counts)
        score = n_cols * consistent_ratio
        if n_cols > 1 and score > best_score:
            best_score = score
            best_sep = sep

    print(f"[INFO] Encodage : {encoding} | Séparateur détecté : {repr(best_sep)}")

    try:
        df = pd.read_csv(filepath, sep=best_sep, encoding=encoding, low_memory=False)
    except pd.errors.ParserError:
        print("[WARN] Lignes mal formatées détectées -> passage en mode tolérant.")
        df = pd.read_csv(
            filepath,
            sep=best_sep,
            encoding=encoding,
            engine="python",
            on_bad_lines="skip",
        )

    print(f"[INFO] Dataset chargé : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    return df


def standardize_fbref_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonise les noms de colonnes selon les différents exports FBref / Kaggle."""
    rename_map = {
        "player": "Player",
        "nation_": "Nation",
        "nation": "Nation",
        "pos_": "Pos",
        "pos": "Pos",
        "team": "Squad",
        "squad": "Squad",
        "league": "Comp",
        "comp": "Comp",
        "season": "Season",
        "age_": "Age",
        "age": "Age",
        "min": "Min",
        "minutes": "Min",
        "Playing Time_Min": "Min",
        "Cmp%_stats_passing": "Cmp_pct",
        "Cmp%": "Cmp_pct",
        "Att 3rd": "Tackles_Att_3rd",
        "Mid 3rd": "Tackles_Mid_3rd",
        "Def 3rd": "Tackles_Def_3rd",
    }
    cols_to_rename = {
        k: v for k, v in rename_map.items() if k in df.columns and v not in df.columns
    }
    return df.rename(columns=cols_to_rename) if cols_to_rename else df.copy()


def detect_minutes_column(df: pd.DataFrame) -> str:
    """Détecte automatiquement le nom de la colonne contenant les minutes jouées."""
    for candidate in ("Min", "Minutes", "Playing Time_Min", "min"):
        if candidate in df.columns:
            return candidate
    raise ValueError("Colonne de minutes introuvable ('Min' ou 'Minutes' attendue).")


# =============================================================================
# ÉTAPES 2 À 4 : AUDIT, NETTOYAGE, PER 90, IMPUTATION, WINSORISATION, Z-SCORE
# =============================================================================
def prepare_players_data(
    df_raw: pd.DataFrame,
    min_minutes: int = MIN_MINUTES_THRESHOLD,
    exclude_goalkeepers: bool = True,
    winsorize_quantiles: tuple[float, float] = WINSORIZE_QUANTILES,
) -> tuple[pd.DataFrame, np.ndarray, list[str], StandardScaler, SimpleImputer, dict]:
    """Prépare les données joueurs (Axe 1) et retourne un rapport d'audit chiffré."""
    df = standardize_fbref_columns(df_raw)

    audit = {
        "n_rows_raw": int(df.shape[0]),
        "n_cols_raw": int(df.shape[1]),
        "missing_values_total_raw": int(df.isna().sum().sum()),
        "duplicates_raw": int(df.duplicated().sum()),
    }

    # 2.1 Suppression des doublons exacts
    df = df.drop_duplicates().reset_index(drop=True)
    audit["n_rows_after_dedup"] = int(df.shape[0])

    # 2.2 Nettoyage des minutes (y compris séparateurs de milliers / virgules) et filtrage >= 900 min
    min_col = detect_minutes_column(df)
    min_clean = (
        df[min_col]
        .astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df[min_col] = pd.to_numeric(min_clean, errors="coerce")
    df = df.dropna(subset=[min_col])
    df = df[df[min_col] >= min_minutes].copy()
    audit["n_rows_after_min_filter"] = int(df.shape[0])
    audit["min_minutes_threshold"] = int(min_minutes)

    # 2.3 Exclusion des gardiens de but (GK)
    if exclude_goalkeepers and "Pos" in df.columns:
        is_gk = df["Pos"].astype(str).str.upper().str.strip() == "GK"
        audit["goalkeepers_excluded"] = int(is_gk.sum())
        df = df[~is_gk].copy()
    else:
        audit["goalkeepers_excluded"] = 0

    df = df.reset_index(drop=True)
    n90_series = df[min_col].astype(float) / 90.0

    # 3.1 Sélection automatique des variables numériques pertinentes (avec gestion des virgules décimales)
    excluded = set(ID_COLUMNS + [min_col, "90s", "90s_calc", "Playing Time_90s", "MP", "Starts"])
    raw_num_cols: list[str] = []
    numeric_updates: dict[str, pd.Series] = {"90s_calc": n90_series}

    for col in df.columns:
        if col in excluded:
            continue
        converted = to_float_series(df[col], default=None)
        if converted.notna().mean() >= 0.70 and converted.nunique(dropna=True) > 2:
            numeric_updates[col] = converted
            raw_num_cols.append(col)

    # 3.2 Normalisation « Per 90 » en un seul bloc (évite la fragmentation du DataFrame)
    feature_cols: list[str] = []
    p90_block: dict[str, pd.Series] = {}

    for col in raw_num_cols:
        is_ratio = any(k in col.lower() for k in RATIO_KEYWORDS)
        if is_ratio:
            feature_cols.append(col)
        else:
            clean_name = col.replace("Tackles_", "Tkl_")
            new_col = f"{clean_name}_p90"
            p90_block[new_col] = numeric_updates[col] / n90_series
            feature_cols.append(new_col)

    base_df = df.drop(columns=list(numeric_updates.keys()), errors="ignore")
    df = pd.concat(
        [
            base_df,
            pd.DataFrame(numeric_updates, index=df.index),
            pd.DataFrame(p90_block, index=df.index),
        ],
        axis=1,
    )

    # 4.1 Imputation par la médiane (robuste aux distributions asymétriques)
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(df[feature_cols])

    # 4.2 Winsorisation douce (écrêtage aux quantiles 0.5% et 99.5%)
    low_q, high_q = winsorize_quantiles
    outliers_clipped = 0
    X_clean = X_imputed.copy()
    for j in range(X_clean.shape[1]):
        lo = np.quantile(X_clean[:, j], low_q)
        hi = np.quantile(X_clean[:, j], high_q)
        clipped_mask = (X_clean[:, j] < lo) | (X_clean[:, j] > hi)
        outliers_clipped += int(clipped_mask.sum())
        X_clean[:, j] = np.clip(X_clean[:, j], lo, hi)

    df = pd.concat(
        [
            df.drop(columns=feature_cols, errors="ignore"),
            pd.DataFrame(X_clean, columns=feature_cols, index=df.index),
        ],
        axis=1,
    )

    # 4.3 Standardisation Z-score : z = (x - mu) / sigma
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    audit["n_features_retained"] = len(feature_cols)
    audit["feature_names"] = feature_cols
    audit["outliers_winsorized_cells"] = outliers_clipped
    audit["n_rows_final"] = int(df.shape[0])

    return df, X_scaled, feature_cols, scaler, imputer, audit


# =============================================================================
# ÉTAPE 5 : AGRÉGATION PONDÉRÉE DES ÉQUIPES & 3 INDICES TACTIQUES (AXE 2)
# =============================================================================
def zscore_series(s: pd.Series) -> pd.Series:
    std = float(s.std())
    if std < 1e-12 or np.isnan(std):
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def find_matching_col(df: pd.DataFrame, candidates: list[str], fallback_substrings: list[str]) -> str | None:
    """Trouve la colonne correspondante dans le DataFrame (nom exact ou sous-chaîne)."""
    for c in candidates:
        if c in df.columns:
            return c
    lower_map = {col.lower(): col for col in df.columns}
    for sub in fallback_substrings:
        sub_l = sub.lower()
        for col_l, orig in lower_map.items():
            if sub_l in col_l:
                return orig
    return None


def prepare_teams_data(df_players: pd.DataFrame) -> pd.DataFrame:
    """Agrège les stats joueurs par Équipe x Saison (pondérées par les minutes)
    et calcule les indices de Possession, Verticalité et Pressing Haut."""
    group_cols = [c for c in ("Squad", "Comp", "Season") if c in df_players.columns]
    if "Squad" not in group_cols:
        raise ValueError(f"Colonne d'équipe introuvable. Colonnes : {df_players.columns.tolist()[:12]}")

    weight_col = detect_minutes_column(df_players)

    col_cmp = find_matching_col(df_players, ["Cmp_p90", "Total_Cmp_p90", "Passing_Cmp_p90"], ["_cmp_p90", "cmp_p90"])
    col_cmp_pct = find_matching_col(df_players, ["Cmp_pct", "Total_Cmp%", "Passing_Cmp%"], ["cmp%", "cmp_pct"])
    col_touches = find_matching_col(df_players, ["Touches_p90", "Touches_Touches_p90"], ["touches_p90"])
    col_long = find_matching_col(df_players, ["Long_Att_p90", "Long_Cmp_p90"], ["long_att_p90", "long"])
    col_crs = find_matching_col(df_players, ["Crs_p90", "Pass Types_Crs_p90", "Passing_Crs_p90"], ["crs_p90"])
    col_tkl_att = find_matching_col(df_players, ["Tkl_Att_3rd_p90", "Tackles_Att 3rd_p90"], ["att 3rd", "att_3rd"])
    col_tkl_mid = find_matching_col(df_players, ["Tkl_Mid_3rd_p90", "Tackles_Mid 3rd_p90"], ["mid 3rd", "mid_3rd"])
    col_tkl_def = find_matching_col(df_players, ["Tkl_Def_3rd_p90", "Tackles_Def 3rd_p90"], ["def 3rd", "def_3rd"])

    metric_map = {
        "cmp": col_cmp,
        "cmp_pct": col_cmp_pct,
        "touches": col_touches,
        "long_att": col_long,
        "crs": col_crs,
        "tkl_att": col_tkl_att,
        "tkl_mid": col_tkl_mid,
        "tkl_def": col_tkl_def,
    }
    print("[INFO] Colonnes mappées pour les indices d'équipe :", metric_map)
    avail_cols = sorted({c for c in metric_map.values() if c is not None})

    work = df_players[group_cols + [weight_col] + avail_cols].copy()
    w_raw = to_float_series(work[weight_col], default=0.0).to_numpy(dtype=float)
    w = np.where(w_raw <= 0, 1.0, w_raw)
    work["_w"] = w
    for col in avail_cols:
        col_vals = to_float_series(work[col], default=0.0).to_numpy(dtype=float)
        work[f"_w_{col}"] = col_vals * work["_w"]

    agg_spec = {"_w": ["count", "sum"]}
    for col in avail_cols:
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
    for col in avail_cols:
        team_df[col] = grouped[f"_w_{col}"] / (team_df["Total_Min"] + 1e-9)

    def get_s(key: str) -> pd.Series:
        c = metric_map[key]
        if c is not None and c in team_df.columns:
            return team_df[c].astype(float)
        return pd.Series(0.0, index=team_df.index)

    s_cmp = get_s("cmp")
    s_cmp_pct = get_s("cmp_pct")
    s_touches = get_s("touches")
    s_long = get_s("long_att")
    s_crs = get_s("crs")
    s_tkl_att = get_s("tkl_att")
    s_tkl_mid = get_s("tkl_mid")
    s_tkl_def = get_s("tkl_def")

    # 1) Indice de Possession
    pos_raw = (
        0.45 * zscore_series(s_cmp)
        + 0.30 * zscore_series(s_cmp_pct)
        + 0.25 * zscore_series(s_touches)
    )

    # 2) Indice de Verticalité (Jeu Direct)
    long_share = s_long / (s_cmp + 1e-6)
    vert_raw = (
        0.55 * zscore_series(long_share)
        + 0.25 * zscore_series(s_long)
        + 0.20 * zscore_series(s_crs)
    )

    # 3) Indice de Pressing Haut
    total_tkl = s_tkl_att + s_tkl_mid + s_tkl_def + 1e-6
    high_press_ratio = (s_tkl_att + 0.5 * s_tkl_mid) / total_tkl
    press_raw = (
        0.55 * zscore_series(s_tkl_att)
        + 0.30 * zscore_series(high_press_ratio)
        + 0.15 * zscore_series(s_tkl_mid)
    )

    team_df["Indice_Possession"] = zscore_series(pos_raw)
    team_df["Indice_Verticalite"] = zscore_series(vert_raw)
    team_df["Indice_Pressing_Haut"] = zscore_series(press_raw)

    for col in ("Indice_Possession", "Indice_Verticalite", "Indice_Pressing_Haut"):
        c_min, c_max = float(team_df[col].min()), float(team_df[col].max())
        denom = (c_max - c_min) if (c_max - c_min) > 1e-9 else 1.0
        team_df[f"{col}_100"] = 100.0 * (team_df[col] - c_min) / denom

    return team_df


# =============================================================================
# ÉTAPE 6 : EXÉCUTION, CONTRÔLE QUALITÉ ET SAUVEGARDE
# =============================================================================
def run_data_preparation(input_csv: str, output_dir: str = "output_prepared") -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df_raw = load_csv_robust(input_csv)
    df_players, X_scaled, feature_cols, scaler, imputer, audit = prepare_players_data(df_raw)
    df_teams = prepare_teams_data(df_players)

    assert not np.isnan(X_scaled).any(), "Erreur : des NaN subsistent dans X_scaled."
    assert np.allclose(X_scaled.mean(axis=0), 0, atol=1e-6), "Erreur : moyenne != 0."
    assert np.allclose(X_scaled.std(axis=0), 1, atol=1e-6), "Erreur : écart-type != 1."

    df_players.to_csv(out / "players_prepared.csv", index=False)
    df_teams.to_csv(out / "teams_prepared.csv", index=False)
    np.save(out / "X_players_scaled.npy", X_scaled)

    joblib.dump(
        {
            "imputer": imputer,
            "scaler": scaler,
            "feature_cols": feature_cols,
            "feature_medians": df_players[feature_cols].median().to_dict(),
        },
        out / "preprocessing_artifacts.joblib",
    )

    with open(out / "audit_preparation.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("=== PRÉPARATION TERMINÉE AVEC SUCCÈS ===")
    print(f"Lignes brutes          : {audit['n_rows_raw']}")
    print(f"Doublons supprimés     : {audit['duplicates_raw']}")
    print(f"Gardiens exclus        : {audit['goalkeepers_excluded']}")
    print(f"Joueurs conservés      : {audit['n_rows_final']} (>= {audit['min_minutes_threshold']} min)")
    print(f"Variables retenues     : {audit['n_features_retained']}")
    print(f"Cellules winsorisées   : {audit['outliers_winsorized_cells']}")
    print(f"Équipes-saisons créées : {len(df_teams)}")


if __name__ == "__main__":
    run_data_preparation("Top5_League_Players_2017to2024_dataset.csv")