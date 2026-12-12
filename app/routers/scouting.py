"""
app/routers/scouting.py
Objectif 3 — Moteur de recommandation Tactical Fit & Moneyball Transfermarkt.
"""
from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.core.registry import registry

router = APIRouter(prefix="/api", tags=["Objectif 3 — Scouting & Tactical Fit"])


@router.get("/recommend/players-for-team")
def recommend_players_for_team(
    squad: str = Query(...),
    season: int = Query(default=2526),
    role_id: Optional[int] = Query(default=None),
    candidate_season: Optional[int] = Query(default=None),
    max_age: Optional[int] = Query(default=None),
    max_budget_m: Optional[float] = Query(default=None),
    foot_filter: Optional[str] = Query(default="ALL"),
    comp_filter: Optional[str] = Query(default="ALL"),
    min_minutes: int = Query(default=900, ge=600, le=3400),
    exclude_current_squad: bool = Query(default=True),
    algorithm: str = Query(default="logreg_hybrid"),
    sort_mode: str = Query(default="fit"),
    top_n: int = Query(default=12, ge=3, le=30),
):
    """Moteur de Recrutement & Adéquation Tactique Joueur <-> Équipe (multi-algorithmes + Moneyball Transfermarkt)."""
    try:
        target_rid = None if (role_id is None or role_id < 0) else role_id
        cand_sn = None if (candidate_season is None or candidate_season <= 0) else candidate_season

        res = registry.fit_engine.recommend_players(
            squad=squad,
            season=season,
            target_role_id=target_rid,
            candidate_season=cand_sn,
            max_age=float(max_age) if max_age is not None and max_age > 0 else None,
            comp_filter=comp_filter,
            min_minutes=min_minutes,
            exclude_current_squad=exclude_current_squad,
            top_n=250,
        )
        team_style_id = int(res["team"]["style_id"])
        style_col_idx = registry.style_affinity_classes.index(team_style_id)

        filtered_recs = []
        for rec in res["recommendations"]:
            pidx = rec["player_idx"]
            prow = registry.df_players.iloc[pidx]
            mv = float(prow["Market_Value_M"]) if ("Market_Value_M" in prow and pd.notna(prow["Market_Value_M"])) else None
            foot = str(prow["Foot"]) if ("Foot" in prow and pd.notna(prow["Foot"])) else "unknown"
            height_cm = int(round(float(prow["Height_cm"]))) if ("Height_cm" in prow and pd.notna(prow["Height_cm"])) else None
            tm_sub = str(prow["TM_Sub_Position"]) if ("TM_Sub_Position" in prow and pd.notna(prow["TM_Sub_Position"])) else "Unknown"
            contract = str(prow["Contract_Expiration"]) if ("Contract_Expiration" in prow and pd.notna(prow["Contract_Expiration"])) else ""

            if max_budget_m is not None and max_budget_m > 0:
                if mv is None or mv > max_budget_m:
                    continue
            if foot_filter and foot_filter != "ALL":
                if foot.lower() != foot_filter.lower():
                    continue

            lr_style_score = round(float(registry.player_style_probs[pidx, style_col_idx] * 100.0), 1)
            rec["logreg_style_score"] = lr_style_score
            if algorithm == "logreg":
                rec["tactical_fit_score"] = round(0.70 * lr_style_score + 0.30 * rec["role_fit_score"], 1)
            elif algorithm == "logreg_hybrid":
                rec["tactical_fit_score"] = round(
                    0.45 * lr_style_score + 0.30 * rec["style_fit_score"] + 0.25 * rec["role_fit_score"], 1
                )
            elif algorithm == "knn":
                rec["tactical_fit_score"] = rec["style_fit_score"]

            rec["market_value_m"] = round(mv, 2) if mv is not None else None
            rec["foot"] = foot
            rec["height_cm"] = height_cm
            rec["tm_sub_pos"] = tm_sub
            rec["contract_expiration"] = contract

            if mv is not None and mv > 0:
                price_factor = 1.0 / (1.0 + np.log1p(mv / 12.0) * 0.45)
                rec["moneyball_score"] = round(float(rec["tactical_fit_score"] * (0.65 + 0.55 * price_factor)), 1)
            else:
                rec["moneyball_score"] = round(float(rec["tactical_fit_score"] * 0.85), 1)

            filtered_recs.append(rec)

        if sort_mode == "moneyball":
            filtered_recs.sort(key=lambda r: r["moneyball_score"], reverse=True)
        else:
            filtered_recs.sort(key=lambda r: r["tactical_fit_score"], reverse=True)

        moneyball_scatter = [
            {
                "player": r["player"],
                "squad": r["squad"],
                "age": r["age"],
                "fit": r["tactical_fit_score"],
                "mv": r["market_value_m"],
                "moneyball": r["moneyball_score"],
                "foot": r["foot"],
            }
            for r in filtered_recs[:45]
            if r["market_value_m"] is not None
        ]

        res["candidates_evaluated"] = len(filtered_recs)
        res["recommendations"] = filtered_recs[:top_n]
        for rank_i, rec in enumerate(res["recommendations"], start=1):
            rec["rank"] = rank_i
            rec["radar"] = registry.player_radar_payload(rec["player_idx"])

        res["moneyball_scatter"] = moneyball_scatter
        res["algorithm_used"] = algorithm
        res["sort_mode"] = sort_mode
        return res
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
