"""
app/api.py
Point d'entrée FastAPI modulaire (Architecture Clean : core / schemas / routers).
Rétro-compatible avec `uvicorn app.api:app`.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.core.registry import STATIC_DIR
from app.routers import overview, players, scouting, teams


def create_app() -> FastAPI:
    application = FastAPI(
        title="TactiScope IQ — Football Tactical Intelligence Platform",
        version="2.0.0",
        description=(
            "Architecture FastAPI modulaire servant les pipelines ML (PCA 7D, GMM K=9, "
            "HistGradientBoosting, K-Means K=5, LogisticRegression Style-Affinity & Transfermarkt Moneyball)."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def disable_static_cache(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    application.include_router(overview.router)
    application.include_router(players.router)
    application.include_router(teams.router)
    application.include_router(scouting.router)

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    def serve_index():
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Interface statique introuvable.")
        return FileResponse(str(index_path))

    return application


app = create_app()
