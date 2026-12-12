# TactiScope IQ v2.0 — Analyse Tactique en Football par Machine Learning

**Projet de TP / Fin de Module — Master SDSI (S1)**  
**Université Sidi Mohamed Ben Abdellah — Faculté des Sciences et Techniques de Fès (FST Fès)**  
**Réalisé par :** Youssef EL HAMMOUMI · **Encadré par :** Pr. Jamal EL KHAROUBI

---

## Vue d'ensemble

**TactiScope IQ** est une plateforme complète de Machine Learning et d'aide à la décision tactique couvrant **9 saisons du Top 5 Européen (`2017-18` → `2025-26`)**, enrichie avec les valorisations historiques **Transfermarkt**.

- **`13 114` joueurs-saisons** (`11 889` en entraînement sur 8 saisons complètes + `1 225` en inférence hors-échantillon `2025-26`)
- **`876` équipes-saisons** (`780` en entraînement + `96` clubs `2025-26`)
- **`97,54 %` de correspondance Transfermarkt** (`50 149` joueurs, `656 301` valorisations historiques)
- **Application Web interactive 3D** construite en architecture modulaire professionnelle (**FastAPI Clean Architecture + ES Modules + Three.js + Plotly WebGL**, sans Streamlit)

---

## Les 3 Objectifs ML & Comparaison des Algorithmes

| Axe | Algorithmes comparés | Méthode retenue | Résultat clé |
| :--- | :--- | :--- | :--- |
| **Prétraitement** | 178 colonnes brutes vs 36 features Per-90 | **36 variables + PCA 7D** | `77,42 %` variance (**Kaiser = Horn = 7**) |
| **Objectif 1a — Rôles (Non supervisé)** | GMM (`full/diag/tied`), K-Means, CAH Ward | **GMM (`full`, $K=9$)** | `BIC = 284 945,7` · **`3 050` profils hybrides (`23,26 %`)** |
| **Objectif 1b — Rôles (Supervisé)** | HistGB, LogisticRegression, ExtraTrees, RF | **HistGradientBoosting** | **`91,48 %` Accuracy 5-fold CV** (`97,71 %` sur joueurs purs) |
| **Objectif 2 — Styles d'Équipes** | K-Means, Spectral, GMM, CAH Ward, BIRCH | **K-Means ($K=5$)** | **Score `99,3 / 100`** · Stabilité bootstrap **`ARI = 0,9115`** |
| **Objectif 3 — Tactical Fit & Moneyball** | LogReg, HistGB, Hybride, RF, Kernel, k-NN, Mahalanobis | **LogisticRegression (Style-Affinity)** | **`ROC-AUC = 0,8200`** · **`Precision@10 = 70,00 %`** (5-fold `GroupKFold`) |

---

## Architecture du Projet (v2.0 Clean Architecture)

```text
MLProject/
├── app/
│   ├── api.py                  # Factory FastAPI + CORS + Swagger OpenAPI (/docs)
│   ├── core/registry.py        # Singleton ModelRegistry (.joblib + matrices NumPy/Pandas)
│   ├── schemas/models.py       # Schémas Pydantic v2
│   ├── routers/                # Routeurs métier : overview, players, teams, scouting
│   └── static/
│       ├── index.html          # App Shell SaaS moderne (topbar, Ctrl+K, 3 thèmes pro)
│       ├── css/                # Design System : tokens.css, layout.css, components.css
│       └── js/                 # 12 ES Modules natifs (api, state, theme, pitch3d + 7 vues)
├── src/
│   ├── config.py               # 36 features tactiques Per-90, labels FR, constantes
│   ├── data_preparation.py     # Audit, nettoyage, winsorisation, standardisation Z-score
│   ├── pca_analysis.py         # PCA (Kaiser + Horn Parallel Analysis)
│   ├── player_clustering.py    # Grille GMM (27 modèles) vs K-Means vs CAH + hybrides
│   ├── validation.py           # Validation croisée 5-fold (4 classifieurs) + Feature Importance
│   ├── team_styles.py          # 3 indices collectifs + benchmark 5 algos + trajectoires
│   ├── tactical_fit.py         # Moteur Tactical Fit Joueur <-> Équipe
│   ├── tactical_fit_benchmark.py # Benchmark 7 algos ML en 5-fold GroupKFold
│   ├── transfermarkt_enrichment.py # Matching multi-sources & validation Moneyball
│   ├── add_season_2526.py      # Extension hors-échantillon saison 2025-26 (Opta v25)
│   └── generate_tp_report_docx.py # Générateur du Rapport de TP Word
├── models/                     # Modèles entraînés (.joblib)
├── output_prepared/            # Jeux préparés & benchmarks JSON
├── reports/
│   ├── RAPPORT_TP_ML_FOOTBALL.docx  # Rapport de TP synthétique prêt à rendre
│   ├── RAPPORT_TP_ML_FOOTBALL.md    # Version Markdown du rapport de TP
│   └── figures/                     # 15 figures haute résolution (300 DPI)
└── notebooks/                  # Notebook reproductible complet
```

---

## Lancement Rapide en Local

```bash
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
.venv\Scripts\activate      # Windows

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer l'application Web 3D (FastAPI + Three.js + Plotly)
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

- **Application Web 3D :** `http://127.0.0.1:8000`
- **Documentation OpenAPI (Swagger) :** `http://127.0.0.1:8000/docs`
- **Raccourcis clavier intégrés :** `Ctrl + K` pour rechercher instantanément un joueur ou un club sur 9 saisons.
