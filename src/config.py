"""
src/config.py
Configuration centralisée du projet : chemins, reproductibilité, features tactiques
et métadonnées métier (Top 5 Européen, 8 saisons 2017-2025).
"""
from __future__ import annotations

from pathlib import Path

# =============================================================================
# 1. REPRODUCTIBILITÉ & CHEMINS
# =============================================================================
RANDOM_STATE: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DATASET_PATH: Path = PROJECT_ROOT / "Top5_League_Players_2017to2024_dataset.csv"
OUTPUT_DIR: Path = PROJECT_ROOT / "output_prepared"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

MIN_MINUTES_THRESHOLD: int = 900
WINSORIZE_QUANTILES: tuple[float, float] = (0.005, 0.995)

# =============================================================================
# 2. COLONNES D'IDENTIFICATION & MÉTADONNÉES JOUEURS
# =============================================================================
META_COLUMNS: list[str] = [
    "Player",
    "Nation",
    "Pos",
    "Squad",
    "Comp",
    "Season",
    "Season_Label",
    "Age",
    "Min",
    "90s_calc",
]

# =============================================================================
# 3. SÉLECTION DES 36 VARIABLES TACTIQUES (5 PILIERS ÉQUILIBRÉS)
#    - Zéro doublon exact FBref
#    - Zéro variable doublement divisée par 90s
#    - Zéro variable de temps de jeu ou de résultat collectif (pas de leakage)
# =============================================================================
TACTICAL_PILLARS: dict[str, list[str]] = {
    "Création & Finition": [
        "Expected_npxG_p90",
        "Expected_xAG_p90",
        "Standard_Sh/90",
        "Standard_SoT%",
        "SCA_SCA_p90",
        "PPA__p90",
        "CrsPA__p90",
    ],
    "Progression & Percussion": [
        "Progression_PrgC_p90",
        "Progression_PrgP_p90",
        "Progression_PrgR_p90",
        "Carries_1/3_p90",
        "Carries_CPA_p90",
        "Take-Ons_Att_p90",
        "Take-Ons_Succ%",
    ],
    "Passes & Distribution": [
        "Total_Cmp_p90",
        "Total_Cmp%",
        "Long_Att_p90",
        "Long_Cmp%",
        "1/3__p90",
        "Pass Types_Crs_p90",
        "Pass Types_Sw_p90",
        "Pass Types_TB_p90",
    ],
    "Occupation Spatiale (Touches)": [
        "Touches_Def 3rd_p90",
        "Touches_Mid 3rd_p90",
        "Touches_Att 3rd_p90",
        "Touches_Att Pen_p90",
    ],
    "Activité Défensive & Duels": [
        "Tkl_Def 3rd_p90",
        "Tkl_Mid 3rd_p90",
        "Tkl_Att 3rd_p90",
        "Challenges_Tkl%",
        "Int__p90",
        "Blocks_Blocks_p90",
        "Clr__p90",
        "Performance_Recov_p90",
        "Aerial Duels_Won_p90",
        "Aerial Duels_Won%",
    ],
}

TACTICAL_FEATURES: list[str] = [
    feat for feats in TACTICAL_PILLARS.values() for feat in feats
]

# Mapping de chaque variable tactique vers sa colonne source brute dans le CSV FBref
# True = déjà un ratio/pourcentage/Per 90 (NE PAS diviser par 90s)
# False = total brut sur la saison (À DIVISER par 90s)
TACTICAL_FEATURE_SPEC: dict[str, tuple[str, bool]] = {
    # 1. Création & Finition
    "Expected_npxG_p90": ("Expected_npxG", False),
    "Expected_xAG_p90": ("Expected_xAG", False),
    "Standard_Sh/90": ("Standard_Sh/90", True),
    "Standard_SoT%": ("Standard_SoT%", True),
    "SCA_SCA_p90": ("SCA_SCA", False),
    "PPA__p90": ("PPA_", False),
    "CrsPA__p90": ("CrsPA_", False),
    # 2. Progression & Percussion
    "Progression_PrgC_p90": ("Progression_PrgC", False),
    "Progression_PrgP_p90": ("Progression_PrgP", False),
    "Progression_PrgR_p90": ("Progression_PrgR", False),
    "Carries_1/3_p90": ("Carries_1/3", False),
    "Carries_CPA_p90": ("Carries_CPA", False),
    "Take-Ons_Att_p90": ("Take-Ons_Att", False),
    "Take-Ons_Succ%": ("Take-Ons_Succ%", True),
    # 3. Passes & Distribution
    "Total_Cmp_p90": ("Total_Cmp", False),
    "Total_Cmp%": ("Total_Cmp%", True),
    "Long_Att_p90": ("Long_Att", False),
    "Long_Cmp%": ("Long_Cmp%", True),
    "1/3__p90": ("1/3_", False),
    "Pass Types_Crs_p90": ("Pass Types_Crs", False),
    "Pass Types_Sw_p90": ("Pass Types_Sw", False),
    "Pass Types_TB_p90": ("Pass Types_TB", False),
    # 4. Occupation Spatiale (Touches)
    "Touches_Def 3rd_p90": ("Touches_Def 3rd", False),
    "Touches_Mid 3rd_p90": ("Touches_Mid 3rd", False),
    "Touches_Att 3rd_p90": ("Touches_Att 3rd", False),
    "Touches_Att Pen_p90": ("Touches_Att Pen", False),
    # 5. Activité Défensive & Duels
    "Tkl_Def 3rd_p90": ("Tackles_Def 3rd", False),
    "Tkl_Mid 3rd_p90": ("Tackles_Mid 3rd", False),
    "Tkl_Att 3rd_p90": ("Tackles_Att 3rd", False),
    "Challenges_Tkl%": ("Challenges_Tkl%", True),
    "Int__p90": ("Int_", False),
    "Blocks_Blocks_p90": ("Blocks_Blocks", False),
    "Clr__p90": ("Clr_", False),
    "Performance_Recov_p90": ("Performance_Recov", False),
    "Aerial Duels_Won_p90": ("Aerial Duels_Won", False),
    "Aerial Duels_Won%": ("Aerial Duels_Won%", True),
}

# Colonnes auxiliaires conservées pour le reporting, les indices d'équipe et l'app 3D
# (strictement exclues de la matrice X_tactical_scaled)
AUXILIARY_FEATURE_SPEC: dict[str, tuple[str, bool]] = {
    "Touches_Touches_p90": ("Touches_Touches", False),
    "Performance_Gls": ("Performance_Gls", True),
    "Performance_Ast": ("Performance_Ast", True),
    "Performance_Gls_p90": ("Performance_Gls", False),
    "Performance_Ast_p90": ("Performance_Ast", False),
    "Expected_xG_p90": ("Expected_xG", False),
    "Standard_Dist": ("Standard_Dist", True),
}

# Libellés lisibles en français pour les graphiques et l'interface Web 3D
FEATURE_LABELS_FR: dict[str, str] = {
    "Expected_npxG_p90": "npxG / 90",
    "Expected_xAG_p90": "xAG / 90",
    "Standard_Sh/90": "Tirs / 90",
    "Standard_SoT%": "% Tirs cadrés",
    "SCA_SCA_p90": "Actions menant à un tir (SCA / 90)",
    "PPA__p90": "Passes dans la surface / 90",
    "CrsPA__p90": "Centres dans la surface / 90",
    "Progression_PrgC_p90": "Conduites progressives / 90",
    "Progression_PrgP_p90": "Passes progressives / 90",
    "Progression_PrgR_p90": "Réceptions progressives / 90",
    "Carries_1/3_p90": "Conduites dans le dernier tiers / 90",
    "Carries_CPA_p90": "Conduites dans la surface / 90",
    "Take-Ons_Att_p90": "Dribbles tentés / 90",
    "Take-Ons_Succ%": "% Dribbles réussis",
    "Total_Cmp_p90": "Passes réussies / 90",
    "Total_Cmp%": "% Précision des passes",
    "Long_Att_p90": "Passes longues tentées / 90",
    "Long_Cmp%": "% Précision passes longues",
    "1/3__p90": "Passes dans le dernier tiers / 90",
    "Pass Types_Crs_p90": "Centres / 90",
    "Pass Types_Sw_p90": "Renversements de jeu / 90",
    "Pass Types_TB_p90": "Passes en profondeur / 90",
    "Touches_Def 3rd_p90": "Touches tiers défensif / 90",
    "Touches_Mid 3rd_p90": "Touches tiers médian / 90",
    "Touches_Att 3rd_p90": "Touches tiers offensif / 90",
    "Touches_Att Pen_p90": "Touches surface adverse / 90",
    "Tkl_Def 3rd_p90": "Tacles tiers défensif / 90",
    "Tkl_Mid 3rd_p90": "Tacles tiers médian / 90",
    "Tkl_Att 3rd_p90": "Tacles tiers offensif / 90",
    "Challenges_Tkl%": "% Tacles réussis vs dribbleurs",
    "Int__p90": "Interceptions / 90",
    "Blocks_Blocks_p90": "Blocs défensifs / 90",
    "Clr__p90": "Dégagements / 90",
    "Performance_Recov_p90": "Récupérations de balle / 90",
    "Aerial Duels_Won_p90": "Duels aériens gagnés / 90",
    "Aerial Duels_Won%": "% Duels aériens gagnés",
}
