"""
app/routers/players.py
Objectif 1 — Micro-analyse des joueurs (filtrage NumPy vectorisé < 5ms,
simulateur multi-algorithmes calibré, comparateur Radar).
"""
from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.core.registry import registry
from app.schemas.models import PlayerPredictRequest
from src.config import TACTICAL_FEATURES
from src.player_clustering import compute_normalized_entropy

router = APIRouter(prefix="/api", tags=["Objectif 1 — Profilage Joueurs"])


@router.get("/players")
def list_players(
    comp: Optional[str] = Query(default=None),
    season: Optional[int] = Query(default=None),
    role_id: Optional[int] = Query(default=None),
    only_hybrids: bool = Query(default=False),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=4500, ge=10, le=15000),
):
    n = len(registry.player_records)
    mask = np.ones(n, dtype=bool)
    if comp and comp != "ALL":
        mask &= registry.p_comp_arr == comp
    if season is not None and season > 0:
        mask &= registry.p_season_arr == season
    if role_id is not None and role_id >= 0:
        mask &= registry.p_role_arr == role_id
    if only_hybrids:
        mask &= registry.p_hybrid_arr
    if search and search.strip():
        q = search.strip().lower()
        mask &= registry.p_search_series.str.contains(q, regex=False, na=False).to_numpy()

    idxs = np.flatnonzero(mask)
    total_matched = int(len(idxs))
    if total_matched > limit:
        # Tri vectorisé par (Season desc, Min desc)
        order = np.lexsort((-registry.p_min_arr[idxs], -registry.p_season_arr[idxs]))[:limit]
        idxs = idxs[order]

    recs = registry.player_records
    records = [recs[int(i)] for i in idxs]
    return {"total_matched": total_matched, "returned": len(records), "players": records}


@router.get("/players/{player_idx}")
def get_player_detail(player_idx: int):
    df = registry.df_players
    if player_idx < 0 or player_idx >= len(df):
        raise HTTPException(status_code=404, detail="Joueur introuvable.")
    r = df.iloc[player_idx]
    cid = int(r["Cluster_ID"])

    hist = (
        df[df["Player"] == r["Player"]]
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

    key_stat_fields = [
        ("Expected_npxG_p90", "npxG / 90"),
        ("Expected_xAG_p90", "xAG / 90"),
        ("Standard_Sh/90", "Tirs / 90"),
        ("SCA_SCA_p90", "Création (SCA / 90)"),
        ("Progression_PrgC_p90", "Conduites prog. / 90"),
        ("Progression_PrgP_p90", "Passes prog. / 90"),
        ("Total_Cmp_p90", "Passes réussies / 90"),
        ("Total_Cmp%", "% Passes réussies"),
        ("Take-Ons_Att_p90", "Dribbles tentés / 90"),
        ("Tkl_Mid 3rd_p90", "Tacles médian / 90"),
        ("Int__p90", "Interceptions / 90"),
        ("Clr__p90", "Dégagements / 90"),
    ]
    stats = [
        {
            "key": col,
            "label": lbl,
            "value": round(float(r[col]), 2) if (col in r and pd.notna(r[col])) else None,
        }
        for col, lbl in key_stat_fields
    ]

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
        "market_value_m": round(float(r["Market_Value_M"]), 2) if ("Market_Value_M" in r and pd.notna(r["Market_Value_M"])) else None,
        "foot": str(r["Foot"]) if ("Foot" in r and pd.notna(r["Foot"])) else "unknown",
        "height_cm": int(round(float(r["Height_cm"]))) if ("Height_cm" in r and pd.notna(r["Height_cm"])) else None,
        "tm_sub_pos": str(r["TM_Sub_Position"]) if ("TM_Sub_Position" in r and pd.notna(r["TM_Sub_Position"])) else "Unknown",
        "contract_expiration": str(r["Contract_Expiration"]) if ("Contract_Expiration" in r and pd.notna(r["Contract_Expiration"])) else "",
        "cluster_id": cid,
        "role_name": r["Role_Principal"],
        "role_short": r["Role_Short"],
        "role_color": registry.role_meta[cid]["color"],
        "role_description": registry.role_meta[cid]["description"],
        "prob_principal": round(float(r["Prob_Principal"] * 100.0), 1),
        "role_secondaire": r["Role_Secondaire"],
        "prob_secondaire": round(float(r["Prob_Secondaire"] * 100.0), 1),
        "entropy": round(float(r["Entropy_Norm"]), 3),
        "is_hybrid": bool(r["Is_Hybrid"]),
        "pc1": round(float(r["PC1"]), 3),
        "pc2": round(float(r["PC2"]), 3),
        "pc3": round(float(r["PC3"]), 3),
        "stats": stats,
        "probabilities": registry.player_probabilities(player_idx),
        "radar": registry.player_radar_payload(player_idx),
        "similar_players": registry.nearest_players_pca(registry.x_pca[player_idx], top_k=5, exclude_idx=player_idx),
        "history": hist,
    }


@router.post("/predict/player-role")
def predict_player_role(payload: PlayerPredictRequest):
    """Inférence temps réel multi-algorithmes calibrés (parité train/serving 100%)."""
    raw_df = pd.DataFrame(
        [[float(payload.features.get(feat, registry.feature_medians[feat])) for feat in TACTICAL_FEATURES]],
        columns=TACTICAL_FEATURES,
    )

    x_scaled = registry.preprocess_pipeline.transform(raw_df)
    x_pca = registry.pca_model.transform(x_scaled)
    probs = registry.gmm_model.predict_proba(x_pca)[0]

    # Flux winsorisé strictement identique pour HistGB calibré et LogisticRegression paritaire
    x_win = registry.preprocess_pipeline.named_steps["winsorizer"].transform(
        registry.preprocess_pipeline.named_steps["imputer"].transform(raw_df)
    )
    sup_probs = registry.best_supervised_clf.predict_proba(x_win)[0]
    sup_best_idx = int(np.argmax(sup_probs))
    sup_role_id = int(registry.best_supervised_clf.classes_[sup_best_idx])
    sup_conf = round(float(sup_probs[sup_best_idx] * 100.0), 1)

    lr_probs = registry.lr_role_clf.predict_proba(x_win)[0]
    lr_best_idx = int(np.argmax(lr_probs))
    lr_role_id = int(registry.lr_role_clf.classes_[lr_best_idx])
    lr_conf = round(float(lr_probs[lr_best_idx] * 100.0), 1)

    order_desc = np.argsort(-probs)
    top1, top2 = int(order_desc[0]), int(order_desc[1])
    p1, p2 = float(probs[top1]), float(probs[top2])
    entropy_val = float(compute_normalized_entropy(probs.reshape(1, -1))[0])
    is_hybrid = bool((p1 < registry.hyb_max_p1) and (p2 >= registry.hyb_min_p2))

    line_to_pos = {
        "Défense": "Défenseur (DF)",
        "Milieu": "Milieu de terrain (MF)",
        "Création": "Milieu Offensif / Piston (MF / DF)",
        "Attaque": "Attaquant / Ailier (FW)",
    }
    macro_pos = line_to_pos.get(registry.role_meta[top1]["line"], registry.role_meta[top1]["line"])

    model_votes = [
        {
            "model": "GMM (full, K=9) — Clustering",
            "role_short": registry.role_meta[top1]["short"],
            "confidence_pct": round(p1 * 100.0, 1),
            "cv_metric": "BIC 284,9k • Hybrides",
            "is_winner": True,
        },
        {
            "model": "HistGB (Temperature Scaling)" if registry.is_calibrated else "HistGradientBoosting",
            "role_short": registry.role_meta[sup_role_id]["short"],
            "confidence_pct": sup_conf,
            "cv_metric": "91,5% CV • LogLoss calibré",
            "is_winner": True,
        },
        {
            "model": "LogisticRegression (L2 Parité)",
            "role_short": registry.role_meta[lr_role_id]["short"],
            "confidence_pct": lr_conf,
            "cv_metric": "90,0% CV • Winsorisé",
            "is_winner": False,
        },
    ]

    prob_list = [
        {
            "cluster_id": int(cid),
            "role_name": registry.role_meta[cid]["name"],
            "role_short": registry.role_meta[cid]["short"],
            "color": registry.role_meta[cid]["color"],
            "prob_pct": round(float(probs[cid] * 100.0), 1),
        }
        for cid in order_desc
    ]

    return {
        "cluster_id": top1,
        "role_name": registry.role_meta[top1]["name"],
        "role_short": registry.role_meta[top1]["short"],
        "role_color": registry.role_meta[top1]["color"],
        "role_description": registry.role_meta[top1]["description"],
        "macro_position": macro_pos,
        "prob_principal": round(p1 * 100.0, 1),
        "role_secondaire": registry.role_meta[top2]["name"],
        "role_secondaire_short": registry.role_meta[top2]["short"],
        "prob_secondaire": round(p2 * 100.0, 1),
        "entropy": round(entropy_val, 3),
        "is_hybrid": is_hybrid,
        "model_votes": model_votes,
        "supervised_prediction": {
            "model_name": registry.best_supervised_name,
            "role_id": sup_role_id,
            "role_name": registry.role_meta[sup_role_id]["name"],
            "role_short": registry.role_meta[sup_role_id]["short"],
            "confidence_pct": sup_conf,
            "agrees_with_gmm": bool(sup_role_id == top1),
        },
        "pc1": round(float(x_pca[0, 0]), 3),
        "pc2": round(float(x_pca[0, 1]), 3),
        "pc3": round(float(x_pca[0, 2]), 3),
        "probabilities": prob_list,
        "radar": {
            "labels": registry.radar_feat_labels,
            "z_values": [round(float(x_scaled[0, registry.feat_index[f]]), 3) for f in registry.radar_feat_keys],
        },
        "similar_players": registry.nearest_players_pca(x_pca[0], top_k=5),
    }


@router.get("/compare")
def compare_players(idx_a: int = Query(...), idx_b: int = Query(...)):
    a = get_player_detail(idx_a)
    b = get_player_detail(idx_b)
    deltas = [
        {
            "label": registry.radar_feat_labels[i],
            "a_raw": a["radar"]["raw_values"][i],
            "b_raw": b["radar"]["raw_values"][i],
            "a_z": a["radar"]["z_values"][i],
            "b_z": b["radar"]["z_values"][i],
            "diff_z": round(a["radar"]["z_values"][i] - b["radar"]["z_values"][i], 2),
        }
        for i in range(len(registry.radar_feat_keys))
    ]
    return {"player_a": a, "player_b": b, "deltas": deltas}
