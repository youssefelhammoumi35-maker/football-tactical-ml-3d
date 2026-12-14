"""
app/api.py
Point d'entrée FastAPI modulaire (v3.0 — Architecture Clean + SPA Vite/React/TypeScript).
Sert directement le build bundlé `app/web/` avec fallback SPA React Router.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.core.registry import STATIC_DIR
from app.routers import overview, players, scouting, teams

WEB_DIST_DIR = Path(__file__).resolve().parent / "web"


def create_app() -> FastAPI:
    application = FastAPI(
        title="YYI-Tactical Fit — Football Tactical Intelligence Platform",
        version="3.0.0",
        description=(
            "Backend FastAPI modulaire servant les modèles ML (PCA 7D, GMM K=9, HistGB Temperature Scaling, "
            "K-Means K=5, LogisticRegression Style-Affinity + SHAP) et le frontend Vite/React/TypeScript."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def cache_policy(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.endswith(".html"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return response

    application.include_router(overview.router)
    application.include_router(players.router)
    application.include_router(teams.router)
    application.include_router(scouting.router)

    # Assets hashés générés par Vite (`app/web/assets/`)
    assets_dir = WEB_DIST_DIR / "assets"
    if assets_dir.exists():
        application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/favicon.svg", include_in_schema=False)
    def serve_favicon():
        fav = WEB_DIST_DIR / "favicon.svg"
        if fav.exists():
            return FileResponse(str(fav))
        raise HTTPException(status_code=404)

    @application.get("/", include_in_schema=False)
    def serve_root():
        return _serve_spa_index()

    @application.get("/{full_path:path}", include_in_schema=False)
    def serve_spa_fallback(full_path: str):
        # Ne jamais intercepter les routes API ou OpenAPI inexistantes
        if full_path.startswith(("api/", "docs", "redoc", "openapi.json", "assets/", "static/")):
            raise HTTPException(status_code=404, detail="Ressource introuvable.")
        return _serve_spa_index()

    return application


def _serve_spa_index() -> FileResponse:
    spa_index = WEB_DIST_DIR / "index.html"
    if spa_index.exists():
        return FileResponse(str(spa_index))
    legacy_index = STATIC_DIR / "index.html"
    if legacy_index.exists():
        return FileResponse(str(legacy_index))
    raise HTTPException(status_code=404, detail="Frontend non compilé. Exécutez `npm run build` dans frontend/.")


app = create_app()
