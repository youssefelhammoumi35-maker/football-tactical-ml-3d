# TactiScope 3D — Analyse Tactique en Football par Machine Learning

**Projet de Fin de Module — Master Science des Données et Systèmes Intelligents (SDSI — Semestre 1)**  
**Université Sidi Mohamed Ben Abdellah — Faculté des Sciences et Techniques de Fès (FST Fès)**  
- **Réalisé par** : Youssef EL HAMMOUMI  
- **Encadré par** : Pr. Jamal EL KHAROUBI

---

## Présentation du projet

Pipeline complet de Machine Learning appliqué aux **5 grands championnats européens sur 8 saisons (`2017-18` à `2024-25`, 11 889 joueurs-saisons, 780 équipes-saisons)** :

- **Axe 1 (Micro-analyse Joueurs)** : Audit & ingénierie de **36 variables tactiques *Per 90*** (5 piliers), réduction **PCA** (`d* = 7`, `77,42 %` de variance, convergence Kaiser = Analyse Parallèle de Horn), clustering probabiliste **GMM (`full`, `K* = 9`)** identifiant **`2 705` profils hybrides (`22,75 %`)**, validé par **5-fold Stratified CV** (`HistGradientBoosting` : **`91,48 %`** global, **`97,71 %`** sur profils purs, Kappa `0,9023`).
- **Axe 2 (Macro-analyse Équipes)** : Agrégation pondérée par minutes en **3 indices composites corrigés *Per 90*** (`Possession`, `Verticalité`, `Pressing Haut`), segmentation **K-Means (`K* = 5`, `Davies-Bouldin = 1,1013`)** et trajectoires `2017–2025`.
- **Axe 3 (Décisionnel — Recrutement *Tactical Fit*)** : Moteur de recommandation Joueur ↔ Équipe par prototype 36D pondéré par noyau gaussien (`50 % Style + 30 % Rôle GMM + 20 % ADN`).
- **Application Web Spatial 3D (sans Streamlit)** : Backend **FastAPI** (9 endpoints REST) + interface **Three.js WebGL & Plotly 3D** (4 thèmes dont *Broadcast Champions League Night* et *Clair*).

---

## Architecture du dépôt

```text
├── src/
│   ├── config.py                # Configuration, 36 features tactiques, random_state=42
│   ├── preprocessing.py         # QuantileWinsorizer scikit-learn sérialisable
│   ├── data_preparation.py      # Phase 1 : Nettoyage, Per 90, correction Tkl_*_p90 équipes
│   ├── pca_analysis.py          # Phase 2 : PCA, Kaiser + Horn Parallel Analysis (d*=7)
│   ├── player_clustering.py     # Phase 3 : Grille 27 GMM, K-Means/Ward, 9 rôles & hybrides
│   ├── validation.py            # Phase 4 : 5-fold Stratified CV (4 modèles) & Feature Importance
│   ├── team_styles.py           # Phase 5A: K-Means 780 équipes (K*=5), trajectoires 2017–2025
│   ├── tactical_fit.py          # Phase 5B: Moteur de recommandation Joueur <-> Équipe
│   ├── generate_report.py       # Phase 7 : Figures finales 300 DPI & synthèse
│   └── build_final_report.py    # Génération du rapport final Word (.docx) & Markdown
├── app/
│   ├── api.py                   # API REST FastAPI servant les modèles .joblib
│   └── static/                  # Interface Spatial 3D (Three.js + Plotly, 4 thèmes)
├── models/                      # Modèles et pipelines entraînés (.joblib)
├── output_prepared/             # Datasets propres, matrices .npy et métriques JSON
├── notebooks/                   # Notebook récapitulatif interactif (.ipynb)
├── reports/
│   ├── figures/                 # 13 figures académiques haute résolution (300 DPI)
│   ├── RAPPORT_FINAL_MASTER_SDSI.docx
│   ├── RAPPORT_FINAL_MASTER_SDSI.md
│   └── PLAN_SOUTENANCE_SLIDES.md
└── requirements.txt
```

---

## Installation & Lancement rapide

```bash
python -m venv .venv
# Windows PowerShell :
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Lancer l'application Web 3D (modèles déjà entraînés inclus)

```bash
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

- **Interface Web 3D** : `http://127.0.0.1:8000`
- **Documentation API (Swagger)** : `http://127.0.0.1:8000/docs`

### Ré-exécuter l'intégralité du pipeline ML (`random_state = 42`)

```bash
python -m src.data_preparation
python -m src.pca_analysis
python -m src.player_clustering
python -m src.validation
python -m src.team_styles
python -m src.tactical_fit
python -m src.generate_report
python -m src.build_final_report
```
