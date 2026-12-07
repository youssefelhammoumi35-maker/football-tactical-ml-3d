# Synthèse Scientifique & Chiffrée — Rapport Master SDSI (S1)
## Analyse Tactique en Football par Apprentissage Automatique (Top 5 Européen, 2017–2025)

---

## 1. Résumé Exécutif & Chiffres Clés du Projet

Ce projet met en œuvre un pipeline complet de Machine Learning non supervisé, supervisé et décisionnel sur **8 saisons complètes du Top 5 Européen (`2017-18` à `2024-25`, données FBref / StatsBomb)**, complété par un **moteur de recommandation tactique Joueur ↔ Équipe (*Tactical Fit*)** et une **application Web interactive Spatial 3D (FastAPI + Three.js + Plotly)** :

- **Périmètre brut** : `22 929` lignes × `178` colonnes (`0` doublon).
- **Périmètre joueurs modélisé (Axe 1)** : **`11 889` joueurs-saisons** (>= 900 minutes, `959` gardiens exclus), **`36` variables tactiques** *Per 90* / ratios réparties en **5 piliers équilibrés** (`0` doublon exact, `0` paire |r| >= 0.95, max |r| = `0.9089`).
- **Réduction de dimension (PCA)** : convergence exacte **Kaiser (λ > 1) = Analyse Parallèle de Horn (95e pct) = `7` composantes**, capturant **`77.42` %** de la variance totale (dont **`61.73` %** sur les 3 premiers axes 3D).
- **Profilage probabiliste des joueurs (GMM)** : **`K* = 9` rôles tactiques** (`covariance_type='full'`, `BIC = 284945.7`), révélant **`2 705` profils hybrides** (**`22.75` %**).
- **Validation croisée supervisée (5-fold Stratified CV)** : **`HistGradientBoosting`** atteint **`91.48 % ± 0.37 %`** d'Accuracy (`Macro-F1 = 90.32 %`, `Cohen's Kappa = 0.9023`), avec **`97.71 %`** sur les joueurs purs contre **`70.31 %`** sur les profils hybrides.
- **Macro-analyse des équipes (Axe 2)** : **`780` équipes-saisons** segmentées en **`K* = 5` philosophies de jeu** (`K-Means`, minimum local `Davies-Bouldin = 1.1013`, `Silhouette = 0.2599`).
- **Moteur de Recrutement (*Tactical Fit*)** : scoring 0–100 % combinant prototype 36D pondéré par noyau gaussien (50 %), probabilité GMM (30 %) et alignement ADN collectif (20 %).

---

## 2. Phase 1 — Audit critique & ingénierie des données (`src/data_preparation.py`)

L'audit statistique du jeu préparé initial (`168` variables) a mis en évidence **4 anomalies majeures** corrigées avant toute modélisation :

1. **Bug d'échelle dans l'agrégation Équipes (`Tackles_* 3rd`)** : les colonnes `Tackles_Att 3rd`, `Tackles_Mid 3rd` et `Tackles_Def 3rd` étaient des **totaux bruts saison** et non des ratios *Per 90*, créant un biais structurel sur la **Ligue 1 2019–2020** (arrêt COVID à 28 journées : `Indice_Pressing_Haut` moyen passé de **`-0.702`** avant correction à **`-0.092`** après passage aux vrais `Tkl_* 3rd_p90`) et sur la Bundesliga (34 journées vs 38).
2. **29 variables déjà en ratio / *Per 90* doublement divisées** (`Per 90 Minutes_*`, `GCA90`, `SCA90`, `Standard_Dist`, `Expected_npxG/Sh`, `90s_`) : corrigées par sélection explicite dans `src/config.py`.
3. **Colinéarité extrême** : `23` paires avec |r| >= 0.99 (dont `17` doublons exacts à r = 1.0000) et `33` paires entre `0.95` et `0.99` dans les 168 colonnes brutes → réduites à **`0` paire** |r| >= 0.95 dans les 36 variables tactiques.
4. **Suppression du *feature leakage* métier** : exclusion des variables de temps de jeu (`MP`, `Starts`, `Subs`) et de résultats collectifs (`Team Success_PPM`, `+/-`).

*Pipeline scikit-learn sérialisé (`models/preprocessing_pipeline.joblib`)* : `SimpleImputer(median) → QuantileWinsorizer(0.5 %–99.5 %, 3 281 cellules écrêtées) → StandardScaler(Z-score)`.

---

## 3. Phase 2 — Analyse en Composantes Principales (`src/pca_analysis.py`)

- **Sélection du nombre d'axes** : le critère de Kaiser (λ > 1) et l'Analyse Parallèle de Horn (100 réplications Monte Carlo au 95e percentile) convergent exactement vers **`d* = 7` composantes** (`77.42 %` de variance ; compression de `80.6 %` des dimensions).
- **Interprétation métier des 4 premiers axes** :
  - **PC1 (`36.14 %`, λ1 = 13.01)** : *Hauteur sur le terrain* (`Touches_Def 3rd -0.86`, `Clr -0.77` ↔ `PrgR +0.91`, `Touches_Att 3rd +0.86`, `Touches_Att Pen +0.84`).
  - **PC2 (`17.60 %`, λ2 = 6.33)** : *Construction & Contrôle* (`Aerial Won -0.51`, `npxG -0.37` ↔ `PrgP +0.88`, `1/3 +0.78`, `Touches_Mid 3rd +0.72`).
  - **PC3 (`8.00 %`, λ3 = 2.88)** : *Couloirs vs Axe Central* (`CrsPA -0.65`, `Crs -0.54` ↔ `Long_Cmp% +0.73`, `Total_Cmp% +0.45`).
  - **PC4 (`5.24 %`, λ4 = 1.89)** : *Pressing & Harcèlement vs Jeu Long* (`Long_Att -0.45`, `Sw -0.34` ↔ `Tkl_Mid 3rd +0.69`, `Tkl_Att 3rd +0.51`).

---

## 4. Phase 3 — Clustering Probabiliste GMM & Profils Hybrides (`src/player_clustering.py`)

- **Grille de 27 modèles GMM** (`full`, `tied`, `diag` × K ∈ [4, 12]) : la covariance **`full`** domine `diag` et `tied` de **9 800 à 11 100 points de BIC**.
- **Justification de `K* = 9`** : chute marquée du BIC de **`-318.7` points** entre K=8 (`285 264.4`) et K=9 (`284 945.7`), correspondant exactement à la séparation entre **Métronome / Regista** et **Meneur / Créateur Avancé (N°10 & Piston)**, et capturant **98.9 %** de la baisse totale du BIC avant le plateau.
- **Benchmark comparatif à K = 9** :
  - **GMM `full`** : `BIC = 284 945.7`, `Silhouette = 0.1757`, `DB = 1.7164`, `CH = 2 750.5` + **probabilités a posteriori** (`ARI vs K-Means = 0.6256`).
  - **K-Means** : `Silhouette = 0.2006`, `DB = 1.4934`, `CH = 3 221.8` (partition dure sphérique).
  - **CAH Ward** : `Silhouette = 0.1546`, `DB = 1.6891`, `CH = 2 719.6`.

### Taxonomie des 9 rôles découverts

| ID | Rôle Tactique | Effectif | Part | Pureté moy. (p1) | Taux Hybride |
|---|---|---:|---:|---:|---:|
| `C1` | **Défenseur Central Stoppeur** | 1 772 | 14.9 % | 88.0 % | 15.0 % |
| `C8` | **Défenseur Central Relanceur** | 845 | 7.1 % | 83.0 % | 28.3 % |
| `C0` | **Latéral Défensif & Couloir** | 2 063 | 17.4 % | 89.9 % | 12.4 % |
| `C7` | **Meneur / Créateur Avancé (N°10 & Piston)** | 768 | 6.5 % | 78.7 % | 38.0 % |
| `C4` | **Sentinelle / Récupérateur** | 1 574 | 13.2 % | 83.6 % | 22.3 % |
| `C5` | **Métronome / Regista** | 876 | 7.4 % | 80.6 % | 29.6 % |
| `C6` | **Milieu Offensif / Ailier de Liaison** | 1 878 | 15.8 % | 76.9 % | 34.6 % |
| `C3` | **Ailier Percutant / Créateur Élite** | 773 | 6.5 % | 80.1 % | 35.3 % |
| `C2` | **Buteur / Pivot de Surface** | 1 340 | 11.3 % | 92.6 % | 9.0 % |

- **Détection des profils hybrides** (`p1 < 75 %` et `p2 >= 20 %`) : **`2 705` joueurs-saisons (`22.75 %`)**, illustrés par **Rodri** (`64.3 % Meneur/Créateur + 35.7 % Métronome`), **Antoine Griezmann** (`50.1 % Ailier/MO Liaison + 42.3 % Meneur/Créateur`), **Joško Gvardiol** (`45.9 % Métronome + 33.3 % Meneur/Créateur`), **Jules Koundé** (`52.9 % Latéral Défensif + 45.1 % Meneur/Créateur`) et **Jurriën Timber** (`38.4 % Sentinelle + 33.0 % Latéral Défensif`).

---

## 5. Phase 4 — Validation Croisée Supervisée (5-fold CV) & Feature Importance (`src/validation.py`)

| Modèle (5-fold Stratified CV) | Accuracy (μ ± σ) | Macro-F1 | Kappa | Log-Loss | Accuracy Purs | Accuracy Hybrides |
|---|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | 91.48 % ± 0.37 % | 90.32 % | 0.9023 | 0.3309 | **97.71 %** | 70.31 % |
| **LogisticRegression** | 90.02 % ± 0.56 % | 88.42 % | 0.8856 | 0.2619 | **96.81 %** | 66.95 % |
| **ExtraTrees** | 89.35 % ± 0.50 % | 87.50 % | 0.8777 | 0.4022 | **96.06 %** | 66.58 % |
| **RandomForest** | 88.59 % ± 0.50 % | 86.96 % | 0.8692 | 0.3769 | **95.59 %** | 64.84 % |

- **Preuve empirique directe** : `97.71 %` d'Accuracy sur les profils purs (`n = 9 184`), `70.31 %` sur les hybrides (`n = 2 705`), et **0.0 % de confusion** entre rôles tactiquement opposés.
- **Équilibre des 5 piliers (RF MDI)** : Occupation Spatiale (`23.53 %`), Passes & Distribution (`20.94 %`), Progression & Percussion (`19.86 %`), Création & Finition (`18.58 %`), Activité Défensive (`17.09 %`).

### Top 10 Variables les plus discriminantes

| Rang | Variable Tactique | Pilier | Permutation Importance | RF MDI |
|---:|---|---|---:|---:|
| 1 | Touches tiers défensif / 90 | Occupation Spatiale (Touches) | 7.70 pts | 9.08 % |
| 2 | Centres / 90 | Passes & Distribution | 2.88 pts | 5.15 % |
| 3 | Passes dans la surface / 90 | Création & Finition | 2.66 pts | 3.68 % |
| 4 | Passes longues tentées / 90 | Passes & Distribution | 2.58 pts | 3.70 % |
| 5 | Touches tiers offensif / 90 | Occupation Spatiale (Touches) | 2.55 pts | 7.32 % |
| 6 | Tacles tiers médian / 90 | Activité Défensive & Duels | 1.95 pts | 1.60 % |
| 7 | % Tacles réussis vs dribbleurs | Activité Défensive & Duels | 1.80 pts | 1.53 % |
| 8 | Touches surface adverse / 90 | Occupation Spatiale (Touches) | 1.69 pts | 4.33 % |
| 9 | Centres dans la surface / 90 | Création & Finition | 1.58 pts | 3.13 % |
| 10 | Passes réussies / 90 | Passes & Distribution | 1.52 pts | 4.43 % |

---

## 6. Phase 5 — Styles d'Équipes (K-Means), Trajectoires & Moteur *Tactical Fit*

### Les 5 Philosophies de Jeu (`780` équipes-saisons, `K* = 5`, `DB = 1.1013`)

| ID | Philosophie Collective | Effectif | Part | Possession | Verticalité | Pressing Haut |
|---|---|---:|---:|---:|---:|---:|
| `S1` | **Domination Totale (Possession & Pressing Haut)** | 127 | 16.3 % | +1.53 | -0.85 | +1.32 |
| `S4` | **Contrôle Patient & Bloc Médian** | 186 | 23.9 % | +0.43 | -0.81 | -0.18 |
| `S2` | **Gegenpressing & Transitions Directes** | 160 | 20.5 % | -0.27 | +0.36 | +0.66 |
| `S0` | **Bloc Bas Compact & Attentiste** | 181 | 23.2 % | -0.53 | +0.11 | -1.02 |
| `S3` | **Jeu Direct & Transitions Longues** | 126 | 16.1 % | -1.08 | +1.45 | -0.43 |

- **Corrélations des 3 indices** : `Possession ↔ Verticalité = -0.571`, `Possession ↔ Pressing Haut = +0.453`, `Verticalité ↔ Pressing Haut = -0.231`.
- **Pont Micro ↔ Macro (Lift)** : les équipes *Possession & Pressing Haut* sur-représentent `Ailier Percutant (×2.67)`, `Meneur/Créateur (×2.45)`, `DC Relanceur (×2.15)` et `Métronome (×1.62)`, tandis que les équipes *Jeu Direct* sur-représentent `Buteur/Pivot (×1.28)`, `Sentinelle (×1.20)` et `DC Stoppeur (×1.19)`.
- **Moteur *Tactical Fit* (`src/tactical_fit.py`)** : recommande notamment **Marc Casadó (`93.9 %`)** et **João Neves (`92.7 %`)** comme Métronomes U26 pour **Arsenal 2024-25**, **Leonardo Balerdi (`96.3 %`)**, **Dayot Upamecano (`95.7 %`)** et **Pau Cubarsí (`95.0 %`)** comme DC Relanceurs U25 pour le **PSG 2024-25**, et **Arthur Vermeeren (`93.1 %`)** comme Sentinelle U26 pour l'**Atlético Madrid 2024-25**.

---

## 7. Catalogue complet des 13 Figures Haute Résolution (`reports/figures/`)

| Fichier | Taille | Résolution |
|---|---:|---:|
| `fig01_pca_scree_variance.png` | 256 Ko | 300 DPI |
| `fig02_pca_loadings_pc1_pc4.png` | 619 Ko | 300 DPI |
| `fig03_pca_projection_positions.png` | 1929 Ko | 300 DPI |
| `fig04_gmm_bic_benchmark.png` | 517 Ko | 300 DPI |
| `fig05_player_roles_pca_hybrid.png` | 3676 Ko | 300 DPI |
| `fig06_roles_radar_profiles.png` | 1678 Ko | 300 DPI |
| `fig07_cv_benchmark_confusion.png` | 419 Ko | 300 DPI |
| `fig08_feature_importance.png` | 414 Ko | 300 DPI |
| `fig09_team_kmeans_selection.png` | 321 Ko | 300 DPI |
| `fig10_team_styles_trajectories.png` | 946 Ko | 300 DPI |
| `fig11_team_style_role_matrix.png` | 445 Ko | 300 DPI |
| `fig12_tactical_fit_showcase.png` | 608 Ko | 300 DPI |
| `fig13_hybrid_case_studies.png` | 289 Ko | 300 DPI |

---

## 8. Architecture Logicielle & Reproductibilité

- **Pipeline Python reproductible (`random_state = 42`)** : `src/config.py` → `src/data_preparation.py` → `src/pca_analysis.py` → `src/player_clustering.py` → `src/validation.py` → `src/team_styles.py` → `src/tactical_fit.py` → `src/generate_report.py`.
- **Application Web 3D interactive** : `app/api.py` (FastAPI, 9 endpoints REST, zéro warning) + `app/static/` (Three.js Stadium 3D + Plotly WebGL + 4 thèmes dont `UCL Night` et `Clair`).
