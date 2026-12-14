# YYI-Tactical Fit — Analyse Tactique en Football par Machine Learning

**Projet de TP / Fin de Module — Master SDSI (S1)**  
**Université Sidi Mohamed Ben Abdellah — Faculté des Sciences et Techniques de Fès (FST Fès)**  
**Réalisé par :** Youssef EL HAMMOUMI

---

## Vue d'ensemble

**YYI-Tactical Fit** est une plateforme académique et analytique de Machine Learning couvrant **9 saisons du Top 5 Européen (`2017-18` → `2025-26`)**, enrichie avec les valorisations historiques **Transfermarkt**.

- **`13 114` joueurs-saisons** (`11 889` en entraînement sur 8 saisons complètes + `1 225` en inférence hors-échantillon `2025-26`)
- **`876` équipes-saisons** (`780` en entraînement + `96` clubs `2025-26`)
- **`97,54 %` de correspondance Transfermarkt** (`50 149` joueurs, `656 301` valorisations historiques)
- **Architecture Full-Stack moderne (v3.0) :** Backend **FastAPI** modulaire (`core / schemas / routers`) + Frontend **Vite + React 19 + TypeScript** (`React Router v7`, `TanStack Query`, `Three.js`, `Plotly.js`), 100 % autonome hors-ligne et testé par **11 tests `pytest`** + **CI GitHub Actions**.

---

## Les 3 Axes ML & Comparaison des Algorithmes

| Axe | Algorithmes comparés | Méthode retenue | Résultat clé |
| :--- | :--- | :--- | :--- |
| **Prétraitement** | 178 colonnes brutes vs 36 features Per-90 | **36 variables + PCA 7D** | `77,42 %` variance (**Kaiser = Horn = 7**) |
| **Axe 1a — Postes (Non supervisé)** | GMM (`full/diag/tied`), K-Means, CAH Ward | **GMM (`full`, $K=9$)** | `BIC = 284 945,7` · **`3 050` profils hybrides (`23,26 %`)** |
| **Axe 1b — Validation Supervisée** | HistGB, LogisticRegression, ExtraTrees, RF | **HistGB + Temperature Scaling** | **`91,48 %` CV** (`97,71 %` purs) · **Log-Loss `-25,21 %`** ($T=2{,}01$) |
| **Axe 2 — Styles d'Équipes** | K-Means, Spectral, GMM, CAH Ward, BIRCH | **K-Means ($K=5$)** | **Score `99,3 / 100`** · Stabilité bootstrap **`ARI = 0,9115`** |
| **Axe 3 — Tactical Fit & Moneyball** | LogReg, HistGB, Hybride, RF, Kernel, k-NN, Mahalanobis | **LogisticRegression + SHAP** | **`ROC-AUC = 0,8200`** · **`P@10 = 70,0 %`** · Backtest **`227` transferts** (`Lift 1,52×`) |

### Terminologie Football Retenue
- **9 Postes de joueurs :** *Défenseur Central (Stoppeur)*, *Défenseur Central (Relanceur)*, *Arrière Latéral*, *Milieu Défensif (N°6)*, *Milieu Relayeur (N°8)*, *Meneur de Jeu / Piston*, *Milieu Offensif (N°10)*, *Ailier Offensif*, *Avant-Centre (N°9)*.
- **5 Styles d'équipes :** *Jeu de Possession & Pressing Haut*, *Jeu Placé (Bloc Médian)*, *Gegenpressing & Contre-Attaque*, *Défense en Bloc Bas*, *Jeu Direct (Ballons Longs)*.

---

## Architecture du Projet (v3.0)

```text
MLProject/
├── frontend/                   # Application SPA Vite + React 19 + TypeScript (design académique)
│   ├── src/api/client.ts       # Client HTTP typé (TanStack Query)
│   ├── src/types/api.ts        # Contrats TypeScript stricts
│   ├── src/components/         # Layout, Pitch3D (Three.js), PlotlyChart, Icons
│   └── src/pages/              # Synthèse, Données & Préparation, Axes 1/2/3, Benchmarks & Audit
├── app/
│   ├── api.py                  # Factory FastAPI + fallback SPA React Router (`app/web/`)
│   ├── core/registry.py        # Singleton ModelRegistry (caches vectorisés + SHAP analytique)
│   ├── schemas/models.py       # Schémas Pydantic v2
│   ├── routers/                # overview, players, teams, scouting
│   └── web/                    # Build Vite bundlé (autonome hors-ligne)
├── src/                        # Pipeline ML modulaire + run_pipeline.py + ml_optimizations.py
├── tests/                      # 11 tests automatisés pytest (invariants ML + API FastAPI)
├── models/                     # Modèles entraînés & calibrés (.joblib)
├── output_prepared/            # Matrices préparées & benchmarks JSON
├── reports/
│   ├── RAPPORT_TP_ML_FOOTBALL.docx  # Rapport de TP synthétique prêt à rendre
│   └── figures/                     # 15 figures haute résolution (300 DPI)
├── Dockerfile                  # Conteneur multi-stage prêt pour déploiement
└── .github/workflows/ci.yml    # CI GitHub Actions (React build + pytest)
```

---

## Lancement Rapide en Local

```bash
# 1. Créer et activer l'environnement Python
python -m venv .venv
.venv\Scripts\activate      # Windows

# 2. Installer les dépendances Python
pip install -r requirements.txt

# 3. Lancer la plateforme (le build React est déjà inclus dans app/web/)
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Pour développer le frontend en mode Hot-Reload (`Vite Dev Server`) :
```bash
cd frontend
npm install
npm run dev
```

- **Plateforme Web :** `http://127.0.0.1:8000` (raccourci **`Ctrl + K`** pour la recherche globale joueurs/clubs)
- **Documentation OpenAPI (Swagger) :** `http://127.0.0.1:8000/docs`
- **Tests automatisés :** `pytest -v`
