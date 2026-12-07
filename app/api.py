"""
app/api.py
Backend FastAPI servant les vrais modèles .joblib et les données préparées
(11 889 joueurs-saisons, 780 équipes-saisons, 8 saisons 2017-2025).

Endpoints principaux :
  - GET  /                              : Interface Web Spatial 3D (Three.js + Plotly)
  - GET  /api/overview                  : KPI réels, rôles GMM, styles d'équipes, config simulateur
  - GET  /api/players                   : Joueurs filtrés + coordonnées PCA 3D + rôles/hybrides
  - GET  /api/players/{player_idx}      : Fiche détaillée + 9 probabilités + radar + sosies
  - POST /api/predict/player-role       : Simulateur Temps Réel GMM (pipeline sklearn -> PCA -> GMM)
  - GET  /api/compare                   : Comparateur Radar entre 2 vrais joueurs
  - GET  /api/teams                     : 780 équipes-saisons pour le Cube Tactique 3D
  - GET  /api/teams/trajectory/{squad}  : Trajectoire tactique 2017-2025 d'un club
  - GET  /api/recommend/players-for-team: Moteur de Recrutement & Tactical Fit Joueur <-> Équipe
  - GET  /api/metrics                   : Benchmarks complets PCA, GMM, 5-fold CV & Équipes
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import (
    FEATURE_LABELS_FR,
    MODELS_DIR,
    OUTPUT_DIR,
    TACTICAL_FEATURES,
)
from src.player_clustering import RADAR_FEATURES, compute_normalized_entropy
from src.tactical_fit import TacticalFitEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"

# =============================================================================
# 1. CHARGEMENT DES MODÈLES ET DONNÉES AU DÉMARRAGE (ZÉRO DONNÉE SYNTHÉTIQUE)
# =============================================================================
prep_art = joblib.load(MODELS_DIR / "preprocessing_pipeline.joblib")
pca_art = joblib.load(MODELS_DIR / "pca_model.joblib")
gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
team_art = joblib.load(MODELS_DIR / "kmeans_team_styles.joblib")
fit_art = joblib.load(MODELS_DIR / "tactical_fit_engine.joblib")

PREPROCESS_PIPELINE = prep_art["pipeline"]
FEATURE_MEDIANS: dict[str, float] = prep_art["feature_medians"]
FEATURE_P05: dict[str, float] = prep_art["feature_p05"]
FEATURE_P95: dict[str, float] = prep_art["feature_p95"]

PCA_MODEL = pca_art["pca"]
GMM_MODEL = gmm_art["gmm"]
ROLE_META: dict[int, dict] = gmm_art["role_metadata"]
HYB_MAX_P1: float = gmm_art["hybrid_thresholds"]["max_p1"]
HYB_MIN_P2: float = gmm_art["hybrid_thresholds"]["min_p2"]
STYLE_META: dict[int, dict] = team_art["style_metadata"]

DF_PLAYERS = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
X_SCALED = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
X_PCA = np.load(OUTPUT_DIR / "X_pca.npy")
DF_TEAMS = pd.read_csv(OUTPUT_DIR / "teams_clustered.csv")

with open(OUTPUT_DIR / "pca_summary.json", encoding="utf-8") as f:
    PCA_SUMMARY = json.load(f)
with open(OUTPUT_DIR / "clustering_benchmark.json", encoding="utf-8") as f:
    CLUSTERING_BENCHMARK = json.load(f)
with open(OUTPUT_DIR / "validation_summary.json", encoding="utf-8") as f:
    VALIDATION_SUMMARY = json.load(f)
with open(OUTPUT_DIR / "team_styles_summary.json", encoding="utf-8") as f:
    TEAM_STYLES_SUMMARY = json.load(f)

FIT_ENGINE = TacticalFitEngine(
    df_players=DF_PLAYERS,
    X_scaled=X_SCALED,
    df_teams=DF_TEAMS,
    role_metadata=ROLE_META,
    style_metadata=STYLE_META,
    feature_weights=fit_art["feature_weights"],
)

ORDERED_ROLE_IDS = sorted(ROLE_META.keys(), key=lambda c: ROLE_META[c]["order"])
ORDERED_STYLE_IDS = sorted(STYLE_META.keys(), key=lambda s: STYLE_META[s]["order"])
FEAT_INDEX = {f: i for i, f in enumerate(TACTICAL_FEATURES)}
RADAR_FEAT_KEYS = [f for f, _ in RADAR_FEATURES]
RADAR_FEAT_LABELS = [lbl.replace("\n", " ") for _, lbl in RADAR_FEATURES]

# 12 curseurs clés du simulateur temps réel (les 24 autres prennent la médiane réelle)
SIMULATOR_SLIDER_FEATURES: list[dict] = [
    {"key": "Expected_npxG_p90", "label": "npxG / 90", "group": "Offensif", "step": 0.02},
    {"key": "Standard_Sh/90", "label": "Tirs / 90", "group": "Offensif", "step": 0.1},
    {"key": "SCA_SCA_p90", "label": "Création (SCA / 90)", "group": "Offensif", "step": 0.1},
    {"key": "Expected_xAG_p90", "label": "xAG / 90", "group": "Offensif", "step": 0.02},
    {"key": "Progression_PrgC_p90", "label": "Conduites prog. / 90", "group": "Progression", "step": 0.1},
    {"key": "Progression_PrgP_p90", "label": "Passes prog. / 90", "group": "Progression", "step": 0.2},
    {"key": "Take-Ons_Att_p90", "label": "Dribbles tentés / 90", "group": "Progression", "step": 0.1},
    {"key": "Total_Cmp_p90", "label": "Passes réussies / 90", "group": "Distribution", "step": 1.0},
    {"key": "Pass Types_Crs_p90", "label": "Centres / 90", "group": "Distribution", "step": 0.1},
    {"key": "Touches_Def 3rd_p90", "label": "Touches tiers déf. / 90", "group": "Défense", "step": 0.5},
    {"key": "Tkl_Mid 3rd_p90", "label": "Tacles tiers médian / 90", "group": "Défense", "step": 0.05},
    {"key": "Clr__p90", "label": "Dégagements / 90", "group": "Défense", "step": 0.1},
]

# Presets tactiques réels basés sur les centroïdes bruts du GMM
RAW_CENTROIDS = gmm_art["raw_centroids"]
SIMULATOR_PRESETS: dict[str, dict] = {
    "Buteur / Pivot (C2)": {s["key"]: round(float(RAW_CENTROIDS[2][s["key"]]), 2) for s in SIMULATOR_SLIDER_FEATURES},
    "Ailier Percutant (C3)": {s["key"]: round(float(RAW_CENTROIDS[3][s["key"]]), 2) for s in SIMULATOR_SLIDER_FEATURES},
    "Meneur / Piston (C7)": {s["key"]: round(float(RAW_CENTROIDS[7][s["key"]]), 2) for s in SIMULATOR_SLIDER_FEATURES},
    "Métronome / Regista (C5)": {s["key"]: round(float(RAW_CENTROIDS[5][s["key"]]), 2) for s in SIMULATOR_SLIDER_FEATURES},
    "Sentinelle (C4)": {s["key"]: round(float(RAW_CENTROIDS[4][s["key"]]), 2) for s in SIMULATOR_SLIDER_FEATURES},
    "DC Relanceur (C8)": {s["key"]: round(float(RAW_CENTROIDS[8][s["key"]]), 2) for s in SIMULATOR_SLIDER_FEATURES},
    "DC Stoppeur (C1)": {s["key"]: round(float(RAW_CENTROIDS[1][s["key"]]), 2) for s in SIMULATOR_SLIDER_FEATURES},
    "Hybride Box-to-Box (50/50)": {
        s["key"]: round(0.5 * (float(RAW_CENTROIDS[4][s["key"]]) + float(RAW_CENTROIDS[5][s["key"]])), 2)
        for s in SIMULATOR_SLIDER_FEATURES
    },
}

# =============================================================================
# 2. APPLICATION FASTAPI
# =============================================================================
app = FastAPI(
    title="TactiScope 3D — Analyse Tactique Football ML (Master SDSI)",
    version="1.0.0",
    description="API temps réel servant les modèles PCA, GMM, HistGradientBoosting, K-Means et Tactical Fit.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PlayerPredictRequest(BaseModel):
    features: dict[str, float]


def _player_radar_payload(idx: int) -> dict:
    row = DF_PLAYERS.iloc[idx]
    z_vec = X_SCALED[idx]
    return {
        "labels": RADAR_FEAT_LABELS,
        "keys": RADAR_FEAT_KEYS,
        "z_values": [round(float(z_vec[FEAT_INDEX[f]]), 3) for f in RADAR_FEAT_KEYS],
        "raw_values": [round(float(row[f]), 3) for f in RADAR_FEAT_KEYS],
    }


def _player_probabilities(idx: int) -> list[dict]:
    row = DF_PLAYERS.iloc[idx]
    out = []
    for cid in ORDERED_ROLE_IDS:
        out.append(
            {
                "cluster_id": int(cid),
                "role_name": ROLE_META[cid]["name"],
                "role_short": ROLE_META[cid]["short"],
                "color": ROLE_META[cid]["color"],
                "prob_pct": round(float(row[f"Prob_C{cid}"] * 100.0), 1),
            }
        )
    out.sort(key=lambda x: x["prob_pct"], reverse=True)
    return out


def _nearest_players_pca(pca_vec: np.ndarray, top_k: int = 5, exclude_idx: Optional[int] = None) -> list[dict]:
    dists = np.linalg.norm(X_PCA - pca_vec, axis=1)
    if exclude_idx is not None:
        dists[exclude_idx] = np.inf
    idxs = np.argsort(dists)[:top_k]
    out = []
    for i in idxs:
        r = DF_PLAYERS.iloc[int(i)]
        sim = float(np.exp(-0.5 * (dists[int(i)] / 3.2) ** 2) * 100.0)
        out.append(
            {
                "player_idx": int(i),
                "player": r["Player"],
                "squad": r["Squad"],
                "season_label": r["Season_Label"],
                "pos_fbref": r["Pos"],
                "role_short": r["Role_Short"],
                "similarity_pct": round(sim, 1),
            }
        )
    return out


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Interface statique introuvable.")
    return FileResponse(str(index_path))


@app.get("/api/overview")
def get_overview():
    sliders = []
    for s in SIMULATOR_SLIDER_FEATURES:
        k = s["key"]
        sliders.append(
            {
                **s,
                "min": round(float(FEATURE_P05[k]), 2),
                "max": round(float(FEATURE_P95[k] * 1.15), 2),
                "median": round(float(FEATURE_MEDIANS[k]), 2),
            }
        )

    roles = CLUSTERING_BENCHMARK["roles"]
    styles = TEAM_STYLES_SUMMARY["styles"]

    # Coordonnées 3D (x, z sur terrain normalisé [-1, 1]) pour la scène holographique Three.js
    pitch_positions = {
        1: {"x": -0.68, "z": -0.18},  # DC Stoppeur
        8: {"x": -0.60, "z": 0.22},   # DC Relanceur
        0: {"x": -0.35, "z": -0.66},  # Latéral Défensif
        4: {"x": -0.18, "z": -0.05},  # Sentinelle
        5: {"x": 0.04, "z": 0.25},    # Métronome
        7: {"x": 0.25, "z": -0.58},   # Meneur / Créateur & Piston
        6: {"x": 0.42, "z": 0.35},    # Ailier / MO Liaison
        3: {"x": 0.65, "z": -0.42},   # Ailier Percutant
        2: {"x": 0.78, "z": 0.05},    # Buteur / Pivot
    }
    for r in roles:
        r["pitch_pos"] = pitch_positions.get(r["cluster_id"], {"x": 0.0, "z": 0.0})

    seasons_info = (
        DF_PLAYERS[["Season", "Season_Label"]]
        .drop_duplicates()
        .sort_values("Season", ascending=False)
        .to_dict(orient="records")
    )
    comps = sorted(DF_PLAYERS["Comp"].dropna().unique().tolist())
    squads = sorted(DF_TEAMS["Squad"].dropna().unique().tolist())

    return {
        "kpis": {
            "n_players": int(len(DF_PLAYERS)),
            "n_teams": int(len(DF_TEAMS)),
            "n_seasons": len(seasons_info),
            "n_tactical_features": len(TACTICAL_FEATURES),
            "pca_components": int(PCA_SUMMARY["n_components_selected"]),
            "pca_variance_pct": float(PCA_SUMMARY["selection_criteria"]["selected_cum_variance_pct"]),
            "pca_3d_variance_pct": float(PCA_SUMMARY["selection_criteria"]["pc1_pc3_cum_variance_pct"]),
            "n_roles": len(roles),
            "n_hybrids": int(CLUSTERING_BENCHMARK["selected_model"]["n_hybrids"]),
            "hybrid_pct": float(CLUSTERING_BENCHMARK["selected_model"]["hybrid_pct"]),
            "cv_best_model": VALIDATION_SUMMARY["best_model"],
            "cv_accuracy_pct": round(float(VALIDATION_SUMMARY["cv_benchmark"][0]["accuracy_mean"] * 100.0), 2),
            "cv_pure_accuracy_pct": round(float(VALIDATION_SUMMARY["cv_benchmark"][0]["accuracy_pure_players"] * 100.0), 2),
            "n_team_styles": len(styles),
        },
        "seasons": seasons_info,
        "comps": comps,
        "squads": squads,
        "roles": roles,
        "styles": styles,
        "radar_labels": RADAR_FEAT_LABELS,
        "simulator_sliders": sliders,
        "simulator_presets": SIMULATOR_PRESETS,
    }


@app.get("/api/players")
def list_players(
    comp: Optional[str] = Query(default=None),
    season: Optional[int] = Query(default=None),
    role_id: Optional[int] = Query(default=None),
    only_hybrids: bool = Query(default=False),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=4500, ge=10, le=12000),
):
    mask = pd.Series(True, index=DF_PLAYERS.index)
    if comp and comp != "ALL":
        mask &= DF_PLAYERS["Comp"] == comp
    if season is not None and season > 0:
        mask &= DF_PLAYERS["Season"] == season
    if role_id is not None and role_id >= 0:
        mask &= DF_PLAYERS["Cluster_ID"] == role_id
    if only_hybrids:
        mask &= DF_PLAYERS["Is_Hybrid"] == True  # noqa: E712
    if search and search.strip():
        q = search.strip()
        mask &= (
            DF_PLAYERS["Player"].str.contains(q, case=False, na=False)
            | DF_PLAYERS["Squad"].str.contains(q, case=False, na=False)
        )

    sub = DF_PLAYERS[mask]
    total_matched = int(len(sub))
    if len(sub) > limit:
        sub = sub.sort_values(["Season", "Min"], ascending=[False, False]).head(limit)

    records = []
    for idx, r in sub.iterrows():
        cid = int(r["Cluster_ID"])
        records.append(
            {
                "idx": int(idx),
                "player": r["Player"],
                "squad": r["Squad"],
                "comp": r["Comp"],
                "season": int(r["Season"]),
                "season_label": r["Season_Label"],
                "age": int(r["Age"]) if pd.notna(r["Age"]) else None,
                "pos": r["Pos"],
                "min": int(r["Min"]),
                "cluster_id": cid,
                "role_short": r["Role_Short"],
                "role_name": r["Role_Principal"],
                "role_color": ROLE_META[cid]["color"],
                "prob_principal": round(float(r["Prob_Principal"] * 100.0), 1),
                "role_secondaire": ROLE_META[int(r["Cluster_Secondaire_ID"])]["short"],
                "prob_secondaire": round(float(r["Prob_Secondaire"] * 100.0), 1),
                "entropy": round(float(r["Entropy_Norm"]), 3),
                "is_hybrid": bool(r["Is_Hybrid"]),
                "pc1": round(float(r["PC1"]), 3),
                "pc2": round(float(r["PC2"]), 3),
                "pc3": round(float(r["PC3"]), 3),
                "npxg": round(float(r["Expected_npxG_p90"]), 2),
                "xag": round(float(r["Expected_xAG_p90"]), 2),
                "sca": round(float(r["SCA_SCA_p90"]), 2),
                "prgp": round(float(r["Progression_PrgP_p90"]), 2),
            }
        )

    return {"total_matched": total_matched, "returned": len(records), "players": records}


@app.get("/api/players/{player_idx}")
def get_player_detail(player_idx: int):
    if player_idx < 0 or player_idx >= len(DF_PLAYERS):
        raise HTTPException(status_code=404, detail="Joueur introuvable.")
    r = DF_PLAYERS.iloc[player_idx]
    cid = int(r["Cluster_ID"])

    # Historique des saisons du même joueur
    hist = (
        DF_PLAYERS[DF_PLAYERS["Player"] == r["Player"]]
        .sort_values("Season")
        .apply(
            lambda x: {
                "idx": int(x.name),
                "season_label": x["Season_Label"],
                "squad": x["Squad"],
                "role_short": x["Role_Short"],
                "prob_principal": round(float(x["Prob_Principal"] * 100.0), 1),
                "is_hybrid": bool(x["Is_Hybrid"]),
            },
            axis=1,
        )
        .tolist()
    )

    return {
        "idx": player_idx,
        "player": r["Player"],
        "nation": r["Nation"],
        "squad": r["Squad"],
        "comp": r["Comp"],
        "season": int(r["Season"]),
        "season_label": r["Season_Label"],
        "age": int(r["Age"]) if pd.notna(r["Age"]) else None,
        "pos": r["Pos"],
        "min": int(r["Min"]),
        "gls": int(round(float(r["Performance_Gls"]))) if "Performance_Gls" in r else 0,
        "ast": int(round(float(r["Performance_Ast"]))) if "Performance_Ast" in r else 0,
        "cluster_id": cid,
        "role_name": r["Role_Principal"],
        "role_short": r["Role_Short"],
        "role_color": ROLE_META[cid]["color"],
        "role_description": ROLE_META[cid]["description"],
        "prob_principal": round(float(r["Prob_Principal"] * 100.0), 1),
        "role_secondaire": r["Role_Secondaire"],
        "prob_secondaire": round(float(r["Prob_Secondaire"] * 100.0), 1),
        "entropy": round(float(r["Entropy_Norm"]), 3),
        "is_hybrid": bool(r["Is_Hybrid"]),
        "pc1": round(float(r["PC1"]), 3),
        "pc2": round(float(r["PC2"]), 3),
        "pc3": round(float(r["PC3"]), 3),
        "probabilities": _player_probabilities(player_idx),
        "radar": _player_radar_payload(player_idx),
        "similar_players": _nearest_players_pca(X_PCA[player_idx], top_k=5, exclude_idx=player_idx),
        "history": hist,
    }


@app.post("/api/predict/player-role")
def predict_player_role(payload: PlayerPredictRequest):
    """Inférence temps réel : features Per 90 -> Pipeline -> PCA(7D) -> GMM(K=9)."""
    raw_df = pd.DataFrame(
        [[float(payload.features.get(feat, FEATURE_MEDIANS[feat])) for feat in TACTICAL_FEATURES]],
        columns=TACTICAL_FEATURES,
    )

    x_scaled = PREPROCESS_PIPELINE.transform(raw_df)
    x_pca = PCA_MODEL.transform(x_scaled)
    probs = GMM_MODEL.predict_proba(x_pca)[0]

    order_desc = np.argsort(-probs)
    top1, top2 = int(order_desc[0]), int(order_desc[1])
    p1, p2 = float(probs[top1]), float(probs[top2])
    entropy_val = float(compute_normalized_entropy(probs.reshape(1, -1))[0])
    is_hybrid = bool((p1 < HYB_MAX_P1) and (p2 >= HYB_MIN_P2))

    prob_list = [
        {
            "cluster_id": int(cid),
            "role_name": ROLE_META[cid]["name"],
            "role_short": ROLE_META[cid]["short"],
            "color": ROLE_META[cid]["color"],
            "prob_pct": round(float(probs[cid] * 100.0), 1),
        }
        for cid in order_desc
    ]

    return {
        "cluster_id": top1,
        "role_name": ROLE_META[top1]["name"],
        "role_short": ROLE_META[top1]["short"],
        "role_color": ROLE_META[top1]["color"],
        "role_description": ROLE_META[top1]["description"],
        "prob_principal": round(p1 * 100.0, 1),
        "role_secondaire": ROLE_META[top2]["name"],
        "role_secondaire_short": ROLE_META[top2]["short"],
        "prob_secondaire": round(p2 * 100.0, 1),
        "entropy": round(entropy_val, 3),
        "is_hybrid": is_hybrid,
        "pc1": round(float(x_pca[0, 0]), 3),
        "pc2": round(float(x_pca[0, 1]), 3),
        "pc3": round(float(x_pca[0, 2]), 3),
        "probabilities": prob_list,
        "radar": {
            "labels": RADAR_FEAT_LABELS,
            "z_values": [round(float(x_scaled[0, FEAT_INDEX[f]]), 3) for f in RADAR_FEAT_KEYS],
        },
        "similar_players": _nearest_players_pca(x_pca[0], top_k=5),
    }


@app.get("/api/compare")
def compare_players(idx_a: int = Query(...), idx_b: int = Query(...)):
    a = get_player_detail(idx_a)
    b = get_player_detail(idx_b)
    deltas = []
    for i, feat in enumerate(RADAR_FEAT_KEYS):
        deltas.append(
            {
                "label": RADAR_FEAT_LABELS[i],
                "a_raw": a["radar"]["raw_values"][i],
                "b_raw": b["radar"]["raw_values"][i],
                "a_z": a["radar"]["z_values"][i],
                "b_z": b["radar"]["z_values"][i],
                "diff_z": round(a["radar"]["z_values"][i] - b["radar"]["z_values"][i], 2),
            }
        )
    return {"player_a": a, "player_b": b, "deltas": deltas}


@app.get("/api/teams")
def list_teams(
    comp: Optional[str] = Query(default=None),
    season: Optional[int] = Query(default=None),
    style_id: Optional[int] = Query(default=None),
):
    mask = pd.Series(True, index=DF_TEAMS.index)
    if comp and comp != "ALL":
        mask &= DF_TEAMS["Comp"] == comp
    if season is not None and season > 0:
        mask &= DF_TEAMS["Season"] == season
    if style_id is not None and style_id >= 0:
        mask &= DF_TEAMS["Style_ID"] == style_id

    sub = DF_TEAMS[mask]
    records = []
    for _, r in sub.iterrows():
        records.append(
            {
                "squad": r["Squad"],
                "comp": r["Comp"],
                "season": int(r["Season"]),
                "season_label": r["Season_Label"],
                "style_id": int(r["Style_ID"]),
                "style_name": r["Style_Name"],
                "style_short": r["Style_Short"],
                "style_color": r["Style_Color"],
                "possession": round(float(r["Indice_Possession"]), 3),
                "verticalite": round(float(r["Indice_Verticalite"]), 3),
                "pressing_haut": round(float(r["Indice_Pressing_Haut"]), 3),
                "possession_100": round(float(r["Indice_Possession_100"]), 1),
                "verticalite_100": round(float(r["Indice_Verticalite_100"]), 1),
                "pressing_haut_100": round(float(r["Indice_Pressing_Haut_100"]), 1),
                "npxg_p90": round(float(r["Expected_npxG_p90"]), 3),
                "n_players": int(r["N_Players"]),
            }
        )
    return {"total": len(records), "teams": records}


@app.get("/api/teams/trajectory/{squad}")
def get_team_trajectory(squad: str):
    sub = DF_TEAMS[DF_TEAMS["Squad"] == squad].sort_values("Season")
    if len(sub) == 0:
        raise HTTPException(status_code=404, detail=f"Club introuvable : {squad}")
    points = [
        {
            "season": int(r["Season"]),
            "season_label": r["Season_Label"],
            "comp": r["Comp"],
            "style_id": int(r["Style_ID"]),
            "style_short": r["Style_Short"],
            "style_color": r["Style_Color"],
            "possession": round(float(r["Indice_Possession"]), 3),
            "verticalite": round(float(r["Indice_Verticalite"]), 3),
            "pressing_haut": round(float(r["Indice_Pressing_Haut"]), 3),
        }
        for _, r in sub.iterrows()
    ]
    return {"squad": squad, "seasons": points}


@app.get("/api/recommend/players-for-team")
def recommend_players_for_team(
    squad: str = Query(...),
    season: int = Query(default=2425),
    role_id: Optional[int] = Query(default=None),
    candidate_season: Optional[int] = Query(default=None),
    max_age: Optional[int] = Query(default=None),
    comp_filter: Optional[str] = Query(default="ALL"),
    min_minutes: int = Query(default=1200, ge=900, le=3400),
    exclude_current_squad: bool = Query(default=True),
    top_n: int = Query(default=12, ge=3, le=30),
):
    """Moteur de Recrutement & Adéquation Tactique Joueur <-> Équipe."""
    try:
        target_rid = None if (role_id is None or role_id < 0) else role_id
        cand_sn = None if (candidate_season is None or candidate_season <= 0) else candidate_season
        res = FIT_ENGINE.recommend_players(
            squad=squad,
            season=season,
            target_role_id=target_rid,
            candidate_season=cand_sn,
            max_age=float(max_age) if max_age is not None and max_age > 0 else None,
            comp_filter=comp_filter,
            min_minutes=min_minutes,
            exclude_current_squad=exclude_current_squad,
            top_n=top_n,
        )
        # Ajoute le vecteur radar Z-score de chaque joueur recommandé pour comparaison directe
        for rec in res["recommendations"]:
            rec["radar"] = _player_radar_payload(rec["player_idx"])
        return res
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/metrics")
def get_all_metrics():
    return {
        "pca": PCA_SUMMARY,
        "clustering": CLUSTERING_BENCHMARK,
        "validation": VALIDATION_SUMMARY,
        "team_styles": TEAM_STYLES_SUMMARY,
        "feature_labels_fr": FEATURE_LABELS_FR,
    }
