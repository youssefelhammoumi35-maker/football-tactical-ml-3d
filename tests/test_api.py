"""
tests/test_api.py
Tests d'intégration FastAPI (TestClient) sur tous les endpoints métier,
contrats JSON, explicabilité SHAP et budgets de latence API (< 150 ms).
"""
from __future__ import annotations

import time
from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)


def test_health_and_overview():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["players_loaded"] >= 13000
    assert body["seasons_loaded"] >= 9

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    data = ov.json()
    assert data["kpis"]["n_roles"] == 9
    assert data["kpis"]["n_team_styles"] == 5
    assert len(data["simulator_sliders"]) == 12


def test_vectorized_players_latency_and_filters():
    t0 = time.perf_counter()
    r = client.get("/api/players?season=2526&limit=2000")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert r.status_code == 200
    data = r.json()
    assert data["returned"] > 1000
    assert elapsed_ms < 250.0, f"Endpoint /api/players trop lent : {elapsed_ms:.1f} ms"


def test_global_search_and_player_detail():
    gs = client.get("/api/search/global?q=Yamal")
    assert gs.status_code == 200
    players = gs.json()["players"]
    assert len(players) >= 1
    idx = players[0]["idx"]

    det = client.get(f"/api/players/{idx}")
    assert det.status_code == 200
    d = det.json()
    assert len(d["probabilities"]) == 9
    assert len(d["similar_players"]) == 5


def test_live_role_simulator_calibrated_votes():
    r = client.post(
        "/api/predict/player-role",
        json={"features": {"Expected_npxG_p90": 0.65, "Standard_Sh/90": 3.8, "Touches_Def 3rd_p90": 2.0}},
    )
    assert r.status_code == 200
    data = r.json()
    assert len(data["model_votes"]) == 3
    assert abs(sum(p["prob_pct"] for p in data["probabilities"]) - 100.0) < 0.6


def test_teams_cube_and_trajectory():
    t0 = time.perf_counter()
    r = client.get("/api/teams?season=2526")
    assert r.status_code == 200
    assert (time.perf_counter() - t0) * 1000.0 < 150.0
    assert r.json()["total"] == 96

    tr = client.get("/api/teams/trajectory/Arsenal")
    assert tr.status_code == 200
    assert len(tr.json()["seasons"]) >= 8


def test_scouting_tactical_fit_and_shap_explanations():
    r = client.get(
        "/api/recommend/players-for-team?squad=Arsenal&season=2526&role_id=5&max_age=26&min_minutes=600&sort_mode=moneyball&top_n=5"
    )
    assert r.status_code == 200
    data = r.json()
    assert len(data["recommendations"]) == 5
    first = data["recommendations"][0]
    assert "shap_explanation" in first
    assert len(first["shap_explanation"]["top_positive"]) >= 1
    assert "moneyball_score" in first


def test_optimizations_and_metrics_endpoints():
    r1 = client.get("/api/optimizations")
    assert r1.status_code == 200
    assert "calibration_and_parity" in r1.json()

    r2 = client.get("/api/metrics")
    assert r2.status_code == 200
    assert "optimizations" in r2.json()

    r3 = client.get("/api/methodology")
    assert r3.status_code == 200
    m = r3.json()
    assert len(m["pillars"]) == 5
    assert len(m["seasons"]) == 9


def test_spa_routes_return_html():
    for path in ["/", "/donnees", "/axe-1-joueurs", "/axe-2-equipes", "/axe-3-recrutement", "/validation"]:
        r = client.get(path)
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
