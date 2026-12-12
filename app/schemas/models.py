"""
app/schemas/models.py
Schémas Pydantic v2 pour la validation et la documentation OpenAPI (/docs).
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class PlayerPredictRequest(BaseModel):
    features: dict[str, float] = Field(
        ...,
        description="Dictionnaire des statistiques Per 90 du joueur (les variables omises utilisent la médiane du dataset).",
    )


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float
    players_loaded: int
    teams_loaded: int
    seasons_loaded: int
    models_active: list[str]
