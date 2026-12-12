"""
app/routers/teams.py
Objectif 2 — Macro-analyse des styles d'équipes (Cube Tactique 3D & trajectoires 2017–2026).
"""
from __future__ import annotations

from typing import Optional
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.core.registry import registry

router = APIRouter(prefix="/api", tags=["Objectif 2 — Styles d'Équipes"])


@router.get("/teams")
def list_teams(
    comp: Optional[str] = Query(default=None),
    season: Optional[int] = Query(default=None),
    style_id: Optional[int] = Query(default=None),
):
    df = registry.df_teams
    mask = pd.Series(True, index=df.index)
    if comp and comp != "ALL":
        mask &= df["Comp"] == comp
    if season is not None and season > 0:
        mask &= df["Season"] == season
    if style_id is not None and style_id >= 0:
        mask &= df["Style_ID"] == style_id

    sub = df[mask]
    records = [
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
        for _, r in sub.iterrows()
    ]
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
