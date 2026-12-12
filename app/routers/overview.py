"""
app/routers/overview.py
Endpoints globaux : santé API, overview KPI, métriques benchmarks et recherche globale Ctrl+K.
"""
from __future__ import annotations

import json
import time
from fastapi import APIRouter, Query
import pandas as pd

from app.core.registry import (
    PITCH_ROLE_POSITIONS,
    SIMULATOR_SLIDER_FEATURES,
    registry,
)
from app.schemas.models import HealthResponse
from src.config import OUTPUT_DIR, TACTICAL_FEATURES

router = APIRouter(prefix="/api", tags=["Plateforme & Benchmarks"])


@router.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        version="2.0.0",
        uptime_seconds=round(time.time() - registry.started_at, 1),
        players_loaded=int(len(registry.df_players)),
        teams_loaded=int(len(registry.df_teams)),
        seasons_loaded=int(registry.df_players["Season"].nunique()),
        models_active=[
            "PCA(7D)",
            "GMM(full, K=9)",
            registry.best_supervised_name,
            "KMeans(K=5)",
            "LogisticRegression(Style-Affinity)",
        ],
    )


@router.get("/overview")
def get_overview():
    sliders = [
        {
            **s,
            "min": round(float(registry.feature_p05[s["key"]]), 2),
            "max": round(float(registry.feature_p95[s["key"]] * 1.15), 2),
            "median": round(float(registry.feature_medians[s["key"]]), 2),
        }
        for s in SIMULATOR_SLIDER_FEATURES
    ]

    roles = []
    for r in registry.clustering_benchmark["roles"]:
        item = dict(r)
        item["pitch_pos"] = PITCH_ROLE_POSITIONS.get(item["cluster_id"], {"x": 0.0, "z": 0.0})
        roles.append(item)

    styles = registry.team_styles_summary["styles"]

    seasons_info = (
        registry.df_players[["Season", "Season_Label"]]
        .drop_duplicates()
        .sort_values("Season", ascending=False)
        .to_dict(orient="records")
    )
    comps = sorted(registry.df_players["Comp"].dropna().unique().tolist())
    squads = sorted(registry.df_teams["Squad"].dropna().unique().tolist())

    return {
        "kpis": {
            "n_players": int(len(registry.df_players)),
            "n_teams": int(len(registry.df_teams)),
            "n_seasons": len(seasons_info),
            "n_tactical_features": len(TACTICAL_FEATURES),
            "pca_components": int(registry.pca_summary["n_components_selected"]),
            "pca_variance_pct": float(registry.pca_summary["selection_criteria"]["selected_cum_variance_pct"]),
            "pca_3d_variance_pct": float(registry.pca_summary["selection_criteria"]["pc1_pc3_cum_variance_pct"]),
            "n_roles": len(roles),
            "n_hybrids": int(registry.df_players["Is_Hybrid"].sum()),
            "hybrid_pct": round(float(registry.df_players["Is_Hybrid"].mean() * 100.0), 2),
            "cv_best_model": registry.validation_summary["best_model"],
            "cv_accuracy_pct": round(float(registry.validation_summary["cv_benchmark"][0]["accuracy_mean"] * 100.0), 2),
            "cv_pure_accuracy_pct": round(float(registry.validation_summary["cv_benchmark"][0]["accuracy_pure_players"] * 100.0), 2),
            "n_team_styles": len(styles),
            "ecosystem_rows": int(registry.tm_audit["transfermarkt_sources"]["combined_rows_ecosystem"]) if registry.tm_audit else int(len(registry.df_players)),
            "tm_match_rate_pct": float(registry.tm_audit["matching_quality"]["match_rate_pct"]) if registry.tm_audit else 0.0,
        },
        "seasons": seasons_info,
        "comps": comps,
        "squads": squads,
        "roles": roles,
        "styles": styles,
        "radar_labels": registry.radar_feat_labels,
        "simulator_sliders": sliders,
        "simulator_presets": registry.simulator_presets,
    }


@router.get("/search/global")
def global_search(q: str = Query(..., min_length=2), limit: int = Query(default=8, ge=1, le=20)):
    """Recherche rapide multi-entités (joueurs & clubs) pour la palette Ctrl+K."""
    query = q.strip()
    df_p = registry.df_players
    df_t = registry.df_teams

    p_mask = df_p["Player"].str.contains(query, case=False, na=False)
    p_sub = df_p[p_mask].sort_values(["Season", "Min"], ascending=[False, False]).head(limit)

    players = [
        {
            "idx": int(idx),
            "player": r["Player"],
            "squad": r["Squad"],
            "season": int(r["Season"]),
            "season_label": r["Season_Label"],
            "role_short": r["Role_Short"],
            "role_color": registry.role_meta[int(r["Cluster_ID"])]["color"],
            "is_hybrid": bool(r["Is_Hybrid"]),
            "market_value_m": round(float(r["Market_Value_M"]), 1) if ("Market_Value_M" in r and pd.notna(r["Market_Value_M"])) else None,
        }
        for idx, r in p_sub.iterrows()
    ]

    t_mask = df_t["Squad"].str.contains(query, case=False, na=False)
    t_sub = (
        df_t[t_mask]
        .sort_values("Season", ascending=False)
        .drop_duplicates(subset=["Squad"])
        .head(6)
    )
    teams = [
        {
            "squad": r["Squad"],
            "comp": r["Comp"],
            "season": int(r["Season"]),
            "season_label": r["Season_Label"],
            "style_short": r["Style_Short"],
            "style_color": r["Style_Color"],
        }
        for _, r in t_sub.iterrows()
    ]

    return {"query": query, "players": players, "teams": teams}


@router.get("/metrics")
def get_all_metrics():
    fit_bench = registry.tactical_fit_benchmark
    fit_path = OUTPUT_DIR / "tactical_fit_benchmark.json"
    if fit_bench is None and fit_path.exists():
        fit_bench = json.loads(fit_path.read_text(encoding="utf-8"))
    return {
        "pca": registry.pca_summary,
        "clustering": registry.clustering_benchmark,
        "validation": registry.validation_summary,
        "team_styles": registry.team_styles_summary,
        "tactical_fit": fit_bench,
        "transfermarkt": registry.tm_audit,
        "feature_labels_fr": registry.feature_labels_fr,
    }
