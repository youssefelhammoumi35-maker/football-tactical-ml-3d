"""
app/routers/overview.py
Endpoints globaux : santé API, overview KPI, métriques benchmarks, optimisations ML & recherche Ctrl+K.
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
from src.config import FEATURE_LABELS_FR, OUTPUT_DIR, TACTICAL_FEATURES, TACTICAL_PILLARS

router = APIRouter(prefix="/api", tags=["Plateforme & Benchmarks"])


@router.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        version="2.1.0",
        uptime_seconds=round(time.time() - registry.started_at, 1),
        players_loaded=int(len(registry.df_players)),
        teams_loaded=int(len(registry.df_teams)),
        seasons_loaded=int(registry.df_players["Season"].nunique()),
        models_active=[
            "PCA(7D)",
            "GMM(full, K=9)",
            registry.best_supervised_name,
            "KMeans(K=5)",
            "LogisticRegression(Style-Affinity + SHAP)",
        ],
    )


@router.get("/overview")
def get_overview():
    winsor = registry.preprocess_pipeline.named_steps["winsorizer"]
    sliders = [
        {
            **s,
            "min": round(float(winsor.lower_bounds_[registry.feat_index[s["key"]]]), 2),
            "max": round(float(winsor.upper_bounds_[registry.feat_index[s["key"]]]), 2),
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
    query = q.strip().lower()
    mask = registry.p_search_series.str.contains(query, regex=False, na=False).to_numpy()
    idxs = mask.nonzero()[0]
    if len(idxs) > 0:
        order = sorted(idxs, key=lambda i: (registry.p_season_arr[i], registry.p_min_arr[i]), reverse=True)[:limit]
        players = [
            {
                "idx": int(i),
                "player": registry.player_records[i]["player"],
                "squad": registry.player_records[i]["squad"],
                "season": registry.player_records[i]["season"],
                "season_label": registry.player_records[i]["season_label"],
                "role_short": registry.player_records[i]["role_short"],
                "role_color": registry.player_records[i]["role_color"],
                "is_hybrid": registry.player_records[i]["is_hybrid"],
                "market_value_m": registry.player_records[i]["market_value_m"],
            }
            for i in order
        ]
    else:
        players = []

    df_t = registry.df_teams
    t_mask = df_t["Squad"].str.contains(q.strip(), case=False, na=False)
    t_sub = df_t[t_mask].sort_values("Season", ascending=False).drop_duplicates(subset=["Squad"]).head(6)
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

    return {"query": q.strip(), "players": players, "teams": teams}


@router.get("/methodology")
def get_methodology():
    """Données, préparation et volumétrie (page « Données & Préparation » du tableau de bord académique)."""
    audit_path = OUTPUT_DIR / "audit_phase1_tactical.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}

    df_p = registry.df_players
    df_t = registry.df_teams
    season_counts = (
        df_p.groupby(["Season", "Season_Label"]).size().reset_index(name="n_players").sort_values("Season")
    )
    team_counts = df_t.groupby("Season").size().to_dict()
    seasons = [
        {
            "season": int(r["Season"]),
            "season_label": r["Season_Label"],
            "n_players": int(r["n_players"]),
            "n_teams": int(team_counts.get(int(r["Season"]), 0)),
            "is_out_of_time": bool(int(r["Season"]) == 2526),
        }
        for _, r in season_counts.iterrows()
    ]
    leagues = df_p["Comp"].value_counts().sort_index()

    pillars = [
        {
            "name": name,
            "features": [{"key": f, "label": FEATURE_LABELS_FR.get(f, f)} for f in feats],
        }
        for name, feats in TACTICAL_PILLARS.items()
    ]

    return {
        "audit": audit,
        "seasons": seasons,
        "leagues": [{"comp": c, "n_players": int(n)} for c, n in leagues.items()],
        "pillars": pillars,
        "n_players_total": int(len(df_p)),
        "n_teams_total": int(len(df_t)),
        "transfermarkt": registry.tm_audit,
    }


@router.get("/optimizations")
def get_optimizations_audit():
    """Retourne l'audit quantitatif des optimisations ML v2.1 (Calibration, EB, PAdj, LTR, Backtest)."""
    audit_path = OUTPUT_DIR / "ml_optimizations_audit.json"
    if registry.optimizations_audit is not None:
        return registry.optimizations_audit
    if audit_path.exists():
        return json.loads(audit_path.read_text(encoding="utf-8"))
    return {"status": "not_computed"}


@router.get("/metrics")
def get_all_metrics():
    fit_bench = registry.tactical_fit_benchmark
    fit_path = OUTPUT_DIR / "tactical_fit_benchmark.json"
    if fit_bench is None and fit_path.exists():
        fit_bench = json.loads(fit_path.read_text(encoding="utf-8"))
    opt_audit = registry.optimizations_audit
    opt_path = OUTPUT_DIR / "ml_optimizations_audit.json"
    if opt_audit is None and opt_path.exists():
        opt_audit = json.loads(opt_path.read_text(encoding="utf-8"))
    return {
        "pca": registry.pca_summary,
        "clustering": registry.clustering_benchmark,
        "validation": registry.validation_summary,
        "team_styles": registry.team_styles_summary,
        "tactical_fit": fit_bench,
        "transfermarkt": registry.tm_audit,
        "optimizations": opt_audit,
        "feature_labels_fr": registry.feature_labels_fr,
    }
