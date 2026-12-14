"""
app/routers/teams.py
Objectif 2 — Macro-analyse des styles d'équipes (filtrage NumPy vectorisé < 2ms).
"""
from __future__ import annotations

from typing import Optional
import numpy as np
from fastapi import APIRouter, HTTPException, Query

from app.core.registry import registry

router = APIRouter(prefix="/api", tags=["Objectif 2 — Styles d'Équipes"])


@router.get("/teams")
def list_teams(
    comp: Optional[str] = Query(default=None),
    season: Optional[int] = Query(default=None),
    style_id: Optional[int] = Query(default=None),
):
    mask = np.ones(len(registry.team_records), dtype=bool)
    if comp and comp != "ALL":
        mask &= registry.t_comp_arr == comp
    if season is not None and season > 0:
        mask &= registry.t_season_arr == season
    if style_id is not None and style_id >= 0:
        mask &= registry.t_style_arr == style_id

    idxs = np.flatnonzero(mask)
    recs = registry.team_records
    records = [recs[int(i)] for i in idxs]
    return {"total": len(records), "teams": records}


@router.get("/teams/trajectory/{squad}")
def get_team_trajectory(squad: str):
    sub = registry.df_teams[registry.df_teams["Squad"] == squad].sort_values("Season")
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


@router.get("/teams/detail")
def get_team_detail(
    squad: str = Query(...),
    season: Optional[int] = Query(default=None),
):
    """Fiche complète d'une équipe : style K-Means, 3 indices, 10 stats collectives Per 90 et joueurs clés."""
    df = registry.df_teams
    sub = df[df["Squad"].str.lower() == squad.strip().lower()].sort_values("Season", ascending=False)
    if len(sub) == 0:
        sub = df[df["Squad"].str.contains(squad.strip(), case=False, na=False)].sort_values("Season", ascending=False)
    if len(sub) == 0:
        raise HTTPException(status_code=404, detail=f"Équipe introuvable : {squad}")

    if season is not None and season > 0:
        exact = sub[sub["Season"] == season]
        r = exact.iloc[0] if len(exact) > 0 else sub.iloc[0]
    else:
        r = sub.iloc[0]

    sid = int(r["Style_ID"])
    stat_defs = [
        ("Expected_npxG_p90", "npxG moy. / 90"),
        ("Expected_xAG_p90", "xAG moy. / 90"),
        ("SCA_SCA_p90", "Création (SCA / 90)"),
        ("Total_Cmp_p90", "Passes réussies / 90"),
        ("Total_Cmp%", "% Précision passes"),
        ("Progression_PrgP_p90", "Passes prog. / 90"),
        ("Progression_PrgC_p90", "Conduites prog. / 90"),
        ("Long_Att_p90", "Passes longues / 90"),
        ("Tkl_Att 3rd_p90", "Tacles tiers off. / 90"),
        ("Touches_Att 3rd_p90", "Touches tiers off. / 90"),
        ("Performance_Recov_p90", "Récupérations / 90"),
        ("Clr__p90", "Dégagements / 90"),
    ]
    stats = [
        {
            "key": col,
            "label": lbl,
            "value": round(float(r[col]), 2),
        }
        for col, lbl in stat_defs
        if col in r
    ]

    # Joueurs clés de cette équipe sur la saison retenue
    df_p = registry.df_players
    p_sub = (
        df_p[(df_p["Squad"] == r["Squad"]) & (df_p["Season"] == int(r["Season"]))]
        .sort_values("Min", ascending=False)
        .head(6)
    )
    key_players = [
        {
            "idx": int(idx),
            "player": pr["Player"],
            "role_short": pr["Role_Short"],
            "min": int(pr["Min"]),
            "age": int(pr["Age"]) if pr["Age"] == pr["Age"] else None,
        }
        for idx, pr in p_sub.iterrows()
    ]

    available_seasons = [
        {"season": int(x["Season"]), "season_label": str(x["Season_Label"]), "style_short": str(x["Style_Short"])}
        for _, x in sub.iterrows()
    ]

    return {
        "squad": str(r["Squad"]),
        "comp": str(r["Comp"]),
        "season": int(r["Season"]),
        "season_label": str(r["Season_Label"]),
        "n_players": int(r["N_Players"]),
        "style_id": sid,
        "style_name": str(r["Style_Name"]),
        "style_short": str(r["Style_Short"]),
        "style_color": str(r["Style_Color"]),
        "style_description": str(registry.style_meta[sid]["description"]),
        "possession": round(float(r["Indice_Possession"]), 3),
        "verticalite": round(float(r["Indice_Verticalite"]), 3),
        "pressing_haut": round(float(r["Indice_Pressing_Haut"]), 3),
        "possession_100": round(float(r["Indice_Possession_100"]), 1),
        "verticalite_100": round(float(r["Indice_Verticalite_100"]), 1),
        "pressing_haut_100": round(float(r["Indice_Pressing_Haut_100"]), 1),
        "stats": stats,
        "key_players": key_players,
        "available_seasons": available_seasons,
    }
