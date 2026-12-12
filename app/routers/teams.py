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
