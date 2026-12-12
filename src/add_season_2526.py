"""
src/add_season_2526.py
Intégration propre et idempotente de la saison 2025-2026 (Top 5 Européen — 267 colonnes FBref/Opta,
snapshot v25 à 21 journées, 96 clubs) par inférence temporelle hors-échantillon (out-of-time)
à travers les modèles entraînés sur 2017–2025 :
  - preprocessing_pipeline.joblib -> pca_model.joblib -> gmm_player_roles.joblib
  - kmeans_team_styles.joblib (sur les 3 indices composites standardisés sur la référence historique)
  - 34 variables tactiques mappées directement + reconstruction Ridge transparente de Long_Att_p90 (R²=0.917)
    et Long_Cmp% (R²=0.637) depuis TotDist, PrgDist, Cmp, Cmp%, Sw.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.config import (
    MODELS_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    TACTICAL_FEATURES,
)
from src.player_clustering import compute_normalized_entropy
from src.team_styles import STYLE_FEATURES

CSV_2526_PATH = PROJECT_ROOT / "data" / "fbref_2526" / "players_data_2025_2026_267cols.csv"
MIN_MINUTES_2526 = 600  # Proportionnel à >=900 min sur 38 journées (21 journées -> >=600 min, 10+ joueurs/club)

COMP_MAP = {
    "eng Premier League": "ENG-Premier League",
    "es La Liga": "ESP-La Liga",
    "fr Ligue 1": "FRA-Ligue 1",
    "de Bundesliga": "GER-Bundesliga",
    "it Serie A": "ITA-Serie A",
}

# Mapping direct des 34 variables tactiques présentes nativement dans players_data_2025_2026_267cols.csv
# (nom_colonne_2526, is_rate)
DIRECT_MAP_2526: dict[str, tuple[str, bool]] = {
    "Expected_npxG_p90": ("npxG", False),
    "Expected_xAG_p90": ("xAG", False),
    "Standard_Sh/90": ("Sh/90", True),
    "Standard_SoT%": ("SoT%", True),
    "SCA_SCA_p90": ("SCA", False),
    "PPA__p90": ("PPA", False),
    "CrsPA__p90": ("CrsPA", False),
    "Progression_PrgC_p90": ("PrgC", False),
    "Progression_PrgP_p90": ("PrgP", False),
    "Progression_PrgR_p90": ("PrgR", False),
    "Carries_1/3_p90": ("1/3_stats_possession", False),
    "Carries_CPA_p90": ("CPA", False),
    "Take-Ons_Att_p90": ("Att_stats_possession", False),
    "Take-Ons_Succ%": ("Succ%", True),
    "Total_Cmp_p90": ("Cmp", False),
    "Total_Cmp%": ("Cmp%", True),
    "1/3__p90": ("1/3", False),
    "Pass Types_Crs_p90": ("Crs", False),
    "Pass Types_Sw_p90": ("Sw", False),
    "Pass Types_TB_p90": ("TB", False),
    "Touches_Def 3rd_p90": ("Def 3rd_stats_possession", False),
    "Touches_Mid 3rd_p90": ("Mid 3rd_stats_possession", False),
    "Touches_Att 3rd_p90": ("Att 3rd_stats_possession", False),
    "Touches_Att Pen_p90": ("Att Pen", False),
    "Tkl_Def 3rd_p90": ("Def 3rd", False),
    "Tkl_Mid 3rd_p90": ("Mid 3rd", False),
    "Tkl_Att 3rd_p90": ("Att 3rd", False),
    "Challenges_Tkl%": ("Tkl%", True),
    "Int__p90": ("Int", False),
    "Blocks_Blocks_p90": ("Blocks_stats_defense", False),
    "Clr__p90": ("Clr", False),
    "Performance_Recov_p90": ("Recov", False),
    "Aerial Duels_Won_p90": ("Won", False),
    "Aerial Duels_Won%": ("Won%", True),
}

AUX_MAP_2526: dict[str, tuple[str, bool]] = {
    "Touches_Touches_p90": ("Touches", False),
    "Performance_Gls": ("Gls", True),
    "Performance_Ast": ("Ast", True),
    "Performance_Gls_p90": ("Gls", False),
    "Performance_Ast_p90": ("Ast", False),
    "Expected_xG_p90": ("xG", False),
    "Standard_Dist": ("Dist", True),
}


def fit_long_pass_imputers() -> tuple[Ridge, Ridge, list[str]]:
    """Entraîne deux régressions Ridge sur 2017–2025 pour reconstruire Long_Att_p90 et Long_Cmp%."""
    df_hist = pd.read_csv(OUTPUT_DIR / "players_prepared.csv", low_memory=False)
    pred_cols = [
        "Total_TotDist_p90",
        "Total_PrgDist_p90",
        "Total_Cmp_p90",
        "Total_Cmp%",
        "Pass Types_Sw_p90",
        "Pass Types_Crs_p90",
        "1/3__p90",
        "Touches_Def 3rd_p90",
        "Touches_Mid 3rd_p90",
    ]
    X = df_hist[pred_cols].fillna(df_hist[pred_cols].median()).to_numpy(dtype=float)
    y_att = df_hist["Long_Att_p90"].fillna(df_hist["Long_Att_p90"].median()).to_numpy(dtype=float)
    y_pct = df_hist["Long_Cmp%"].fillna(df_hist["Long_Cmp%"].median()).to_numpy(dtype=float)
    m_att = Ridge(alpha=1.0).fit(X, y_att)
    m_pct = Ridge(alpha=1.0).fit(X, y_pct)
    return m_att, m_pct, pred_cols


def ingest_season_2526() -> None:
    if not CSV_2526_PATH.exists():
        raise FileNotFoundError(f"Fichier 2025-26 introuvable : {CSV_2526_PATH}")

    # Chargement des artefacts entraînés (2017–2025)
    prep_art = joblib.load(MODELS_DIR / "preprocessing_pipeline.joblib")
    pca_art = joblib.load(MODELS_DIR / "pca_model.joblib")
    gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
    team_art = joblib.load(MODELS_DIR / "kmeans_team_styles.joblib")

    pipeline = prep_art["pipeline"]
    pca_model = pca_art["pca"]
    gmm_model = gmm_art["gmm"]
    role_meta = gmm_art["role_metadata"]
    hyb_max_p1 = gmm_art["hybrid_thresholds"]["max_p1"]
    hyb_min_p2 = gmm_art["hybrid_thresholds"]["min_p2"]
    km_teams = team_art["kmeans"]
    style_meta = team_art["style_metadata"]

    # Chargement des datasets existants (en retirant d'éventuelles lignes 2526 antérieures -> idempotent!)
    df_tac_hist = pd.read_csv(OUTPUT_DIR / "players_tactical.csv", low_memory=False)
    df_clu_hist = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
    df_tm_hist = pd.read_csv(OUTPUT_DIR / "teams_clustered.csv", low_memory=False)

    keep_mask_p = df_clu_hist["Season"] != 2526
    df_tac_hist = df_tac_hist[df_tac_hist["Season"] != 2526].reset_index(drop=True)
    df_clu_hist = df_clu_hist[keep_mask_p].reset_index(drop=True)
    df_tm_hist = df_tm_hist[df_tm_hist["Season"] != 2526].reset_index(drop=True)

    X_scaled_hist = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")[keep_mask_p.to_numpy()]
    X_pca_hist = np.load(OUTPUT_DIR / "X_pca.npy")[keep_mask_p.to_numpy()]

    # Lecture et nettoyage du CSV 2025-2026
    raw = pd.read_csv(CSV_2526_PATH, low_memory=False)
    raw["Min"] = pd.to_numeric(raw["Min"], errors="coerce")
    raw = raw.dropna(subset=["Min"])
    raw = raw[raw["Min"] >= MIN_MINUTES_2526].copy()
    raw = raw[~raw["Pos"].astype(str).str.upper().str.contains("GK", na=False)].reset_index(drop=True)

    # Harmonisation des métadonnées
    n90 = raw["Min"].astype(float).to_numpy() / 90.0
    # Nation: format FBref historique ex. "fr FRA" -> conserve tel quel ou 3 lettres
    age_num = pd.to_numeric(raw["Age"].astype(str).str.split("-").str[0], errors="coerce")

    meta_2526 = pd.DataFrame(
        {
            "Player": raw["Player"].astype(str),
            "Nation": raw["Nation"].astype(str),
            "Pos": raw["Pos"].astype(str),
            "Squad": raw["Squad"].astype(str),
            "Comp": raw["Comp"].map(COMP_MAP).fillna(raw["Comp"].astype(str)),
            "Season": 2526,
            "Season_Label": "2025-26",
            "Age": age_num,
            "Min": raw["Min"].astype(int),
            "90s_calc": n90,
        }
    )

    # Construction des 34 features tactiques directes
    feat_dict: dict[str, np.ndarray] = {}
    for feat, (src_col, is_rate) in DIRECT_MAP_2526.items():
        vals = pd.to_numeric(raw[src_col], errors="coerce").to_numpy(dtype=float)
        feat_dict[feat] = vals if is_rate else (vals / n90)

    # Reconstruction Ridge de Long_Att_p90 et Long_Cmp%
    m_att, m_pct, _ = fit_long_pass_imputers()
    X_pred_long = np.column_stack(
        [
            pd.to_numeric(raw["TotDist"], errors="coerce").fillna(0.0).to_numpy(dtype=float) / n90,
            pd.to_numeric(raw["PrgDist"], errors="coerce").fillna(0.0).to_numpy(dtype=float) / n90,
            np.nan_to_num(feat_dict["Total_Cmp_p90"], nan=0.0),
            np.nan_to_num(feat_dict["Total_Cmp%"], nan=75.0),
            np.nan_to_num(feat_dict["Pass Types_Sw_p90"], nan=0.0),
            np.nan_to_num(feat_dict["Pass Types_Crs_p90"], nan=0.0),
            np.nan_to_num(feat_dict["1/3__p90"], nan=0.0),
            np.nan_to_num(feat_dict["Touches_Def 3rd_p90"], nan=0.0),
            np.nan_to_num(feat_dict["Touches_Mid 3rd_p90"], nan=0.0),
        ]
    )
    feat_dict["Long_Att_p90"] = np.clip(m_att.predict(X_pred_long), 0.0, 25.0)
    feat_dict["Long_Cmp%"] = np.clip(m_pct.predict(X_pred_long), 15.0, 98.0)

    X_raw_2526_df = pd.DataFrame(feat_dict)[TACTICAL_FEATURES]

    # Projection hors-échantillon (zéro fuite) à travers le pipeline entraîné
    X_imp_2526 = pipeline.named_steps["imputer"].transform(X_raw_2526_df)
    X_win_2526 = pipeline.named_steps["winsorizer"].transform(X_imp_2526)
    X_scaled_2526 = pipeline.named_steps["scaler"].transform(X_win_2526)
    X_pca_2526 = pca_model.transform(X_scaled_2526)
    probs_2526 = gmm_model.predict_proba(X_pca_2526)

    order_desc = np.argsort(-probs_2526, axis=1)
    top1 = order_desc[:, 0]
    top2 = order_desc[:, 1]
    p1 = probs_2526[np.arange(len(probs_2526)), top1]
    p2 = probs_2526[np.arange(len(probs_2526)), top2]
    ent = compute_normalized_entropy(probs_2526)
    is_hyb = (p1 < hyb_max_p1) & (p2 >= hyb_min_p2)

    # Colonnes auxiliaires
    aux_2526 = {}
    for aux_col, (src_col, is_rate) in AUX_MAP_2526.items():
        vals = pd.to_numeric(raw[src_col], errors="coerce")
        s = vals if is_rate else (vals / n90)
        aux_2526[aux_col] = s.fillna(s.median()).to_numpy(dtype=float)

    df_tac_2526 = pd.concat(
        [
            meta_2526.reset_index(drop=True),
            pd.DataFrame(X_win_2526, columns=TACTICAL_FEATURES),
            pd.DataFrame(aux_2526),
        ],
        axis=1,
    )

    pc_cols = [f"PC{i + 1}" for i in range(X_pca_2526.shape[1])]
    df_clu_2526 = pd.concat([df_tac_2526, pd.DataFrame(X_pca_2526, columns=pc_cols)], axis=1)
    df_clu_2526["Cluster_ID"] = top1
    df_clu_2526["Role_Principal"] = [role_meta[c]["name"] for c in top1]
    df_clu_2526["Role_Short"] = [role_meta[c]["short"] for c in top1]
    df_clu_2526["Role_Line"] = [role_meta[c]["line"] for c in top1]
    df_clu_2526["Prob_Principal"] = np.round(p1, 4)
    df_clu_2526["Cluster_Secondaire_ID"] = top2
    df_clu_2526["Role_Secondaire"] = [role_meta[c]["name"] for c in top2]
    df_clu_2526["Prob_Secondaire"] = np.round(p2, 4)
    df_clu_2526["Entropy_Norm"] = np.round(ent, 4)
    df_clu_2526["Is_Hybrid"] = is_hyb
    for cid in range(len(role_meta)):
        df_clu_2526[f"Prob_C{cid}"] = np.round(probs_2526[:, cid], 4)

    # Aligne les colonnes avec df_clu_hist (colonnes Transfermarkt seront régénérées juste après)
    for col in df_clu_hist.columns:
        if col not in df_clu_2526.columns:
            df_clu_2526[col] = np.nan
    df_clu_2526 = df_clu_2526[df_clu_hist.columns]

    # Fusion 9 saisons joueurs
    df_tac_all = pd.concat([df_tac_hist, df_tac_2526], ignore_index=True)
    df_clu_all = pd.concat([df_clu_hist, df_clu_2526], ignore_index=True)
    X_scaled_all = np.vstack([X_scaled_hist, X_scaled_2526])
    X_pca_all = np.vstack([X_pca_hist, X_pca_2526])

    # Agrégation des 96 équipes-saisons 2025-26 sur la MÊME échelle de référence que 2017–2025
    team_metric_cols = [
        "Total_Cmp_p90", "Total_Cmp%", "Touches_Touches_p90", "Long_Att_p90",
        "Pass Types_Crs_p90", "Tkl_Att 3rd_p90", "Tkl_Mid 3rd_p90", "Tkl_Def 3rd_p90",
        "Expected_npxG_p90", "Expected_xAG_p90", "SCA_SCA_p90", "Progression_PrgP_p90",
        "Progression_PrgC_p90", "Touches_Att 3rd_p90", "Touches_Def 3rd_p90",
        "Take-Ons_Att_p90", "Int__p90", "Clr__p90", "Performance_Recov_p90", "Aerial Duels_Won%",
    ]
    rows_t = []
    for (sq, cp, sn, sl), g in df_tac_2526.groupby(["Squad", "Comp", "Season", "Season_Label"]):
        w = g["Min"].to_numpy(dtype=float)
        d = {"Squad": sq, "Comp": cp, "Season": int(sn), "Season_Label": sl, "N_Players": int(len(g)), "Total_Min": float(w.sum())}
        for col in team_metric_cols:
            d[col] = float(np.average(g[col].to_numpy(dtype=float), weights=w))
        rows_t.append(d)
    df_t2526 = pd.DataFrame(rows_t)
    df_t2526["Long_Share"] = df_t2526["Long_Att_p90"] / (df_t2526["Total_Cmp_p90"] + 1e-6)
    tot_tkl = df_t2526["Tkl_Att 3rd_p90"] + df_t2526["Tkl_Mid 3rd_p90"] + df_t2526["Tkl_Def 3rd_p90"] + 1e-6
    df_t2526["High_Press_Ratio"] = (df_t2526["Tkl_Att 3rd_p90"] + 0.5 * df_t2526["Tkl_Mid 3rd_p90"]) / tot_tkl

    # Standardisation des indices 2025-26 sur les moyennes/écarts-types historiques 2017–2025 (zéro dérive d'échelle)
    def z_ref(s_new: pd.Series, ref_col: str) -> pd.Series:
        mu = float(df_tm_hist[ref_col].mean())
        sd = float(df_tm_hist[ref_col].std()) + 1e-9
        return (s_new - mu) / sd

    def z_hist(ref_col: str) -> pd.Series:
        mu = float(df_tm_hist[ref_col].mean())
        sd = float(df_tm_hist[ref_col].std()) + 1e-9
        return (df_tm_hist[ref_col] - mu) / sd

    pos_raw_h = 0.45 * z_hist("Total_Cmp_p90") + 0.30 * z_hist("Total_Cmp%") + 0.25 * z_hist("Touches_Touches_p90")
    vert_raw_h = 0.55 * z_hist("Long_Share") + 0.25 * z_hist("Long_Att_p90") + 0.20 * z_hist("Pass Types_Crs_p90")
    press_raw_h = 0.55 * z_hist("Tkl_Att 3rd_p90") + 0.30 * z_hist("High_Press_Ratio") + 0.15 * z_hist("Tkl_Mid 3rd_p90")

    pos_raw_n = 0.45 * z_ref(df_t2526["Total_Cmp_p90"], "Total_Cmp_p90") + 0.30 * z_ref(df_t2526["Total_Cmp%"], "Total_Cmp%") + 0.25 * z_ref(df_t2526["Touches_Touches_p90"], "Touches_Touches_p90")
    vert_raw_n = 0.55 * z_ref(df_t2526["Long_Share"], "Long_Share") + 0.25 * z_ref(df_t2526["Long_Att_p90"], "Long_Att_p90") + 0.20 * z_ref(df_t2526["Pass Types_Crs_p90"], "Pass Types_Crs_p90")
    press_raw_n = 0.55 * z_ref(df_t2526["Tkl_Att 3rd_p90"], "Tkl_Att 3rd_p90") + 0.30 * z_ref(df_t2526["High_Press_Ratio"], "High_Press_Ratio") + 0.15 * z_ref(df_t2526["Tkl_Mid 3rd_p90"], "Tkl_Mid 3rd_p90")

    df_t2526["Indice_Possession"] = (pos_raw_n - pos_raw_h.mean()) / pos_raw_h.std()
    df_t2526["Indice_Verticalite"] = (vert_raw_n - vert_raw_h.mean()) / vert_raw_h.std()
    df_t2526["Indice_Pressing_Haut"] = (press_raw_n - press_raw_h.mean()) / press_raw_h.std()

    for col in STYLE_FEATURES:
        c_min, c_max = float(df_tm_hist[col].min()), float(df_tm_hist[col].max())
        df_t2526[f"{col}_100"] = np.clip(100.0 * (df_t2526[col] - c_min) / max(c_max - c_min, 1e-9), 0.0, 100.0)

    X_t2526 = df_t2526[STYLE_FEATURES].to_numpy(dtype=float)
    s_ids = km_teams.predict(X_t2526)
    df_t2526["Style_ID"] = s_ids
    df_t2526["Style_Name"] = [style_meta[s]["name"] for s in s_ids]
    df_t2526["Style_Short"] = [style_meta[s]["short"] for s in s_ids]
    df_t2526["Style_Color"] = [style_meta[s]["color"] for s in s_ids]
    df_t2526["Style_Centroid_Dist"] = np.round(np.linalg.norm(X_t2526 - km_teams.cluster_centers_[s_ids], axis=1), 4)

    df_tm_all = pd.concat([df_tm_hist, df_t2526[df_tm_hist.columns]], ignore_index=True)

    # Sauvegardes propres (9 saisons : 2017-18 -> 2025-26)
    df_tac_all.to_csv(OUTPUT_DIR / "players_tactical.csv", index=False)
    df_clu_all.to_csv(OUTPUT_DIR / "players_clustered.csv", index=False)
    np.save(OUTPUT_DIR / "X_tactical_scaled.npy", X_scaled_all)
    np.save(OUTPUT_DIR / "X_pca.npy", X_pca_all)
    df_tm_all.to_csv(OUTPUT_DIR / "teams_clustered.csv", index=False)

    print("=== SAISON 2025-2026 INTÉGRÉE AVEC SUCCÈS (INFÉRENCE HORS-ÉCHANTILLON) ===")
    print(f"Nouveaux joueurs 2025-26 : +{len(df_clu_2526)} (total = {len(df_clu_all):,} sur 9 saisons)")
    print(f"Hybrides détectés 25-26  : {int(is_hyb.sum())} ({is_hyb.mean()*100:.1f} %)")
    print(f"Nouvelles équipes 25-26  : +{len(df_t2526)} (total = {len(df_tm_all)} équipes-saisons)")
    print("\nTop 5 Équipes 2025-26 par Indice de Possession :")
    print(
        df_t2526.nlargest(5, "Indice_Possession")[
            ["Squad", "Comp", "Style_Short", "Indice_Possession", "Indice_Pressing_Haut", "Indice_Verticalite"]
        ].to_string(index=False)
    )
    print("\nExemples de stars 2025-26 classées hors-échantillon :")
    stars = ["Kylian Mbappé", "Lamine Yamal", "Erling Haaland", "Vitinha", "Achraf Hakimi", "Jude Bellingham", "Pedri", "Michael Olise"]
    sub_s = df_clu_2526[df_clu_2526["Player"].isin(stars)]
    print(sub_s[["Player", "Squad", "Pos", "Role_Short", "Prob_Principal", "Role_Secondaire", "Prob_Secondaire", "Is_Hybrid"]].to_string(index=False))


if __name__ == "__main__":
    ingest_season_2526()
