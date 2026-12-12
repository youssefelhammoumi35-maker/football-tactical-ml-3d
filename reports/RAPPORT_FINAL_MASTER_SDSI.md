# RAPPORT DE PROJET DE FIN DE MODULE — MASTER SDSI (S1)
## Analyse Tactique en Football par Apprentissage Automatique (Top 5 Européen, 2017–2025)

> **Profilage Probabiliste des Joueurs (PCA & GMM), Classification des Philosophies d'Équipes (K-Means), Moteur de Recrutement « Tactical Fit » & Application Web Spatial 3D**

- **Établissement** : Université Sidi Mohamed Ben Abdellah — Faculté des Sciences et Techniques de Fès (FST Fès)
- **Réalisé par** : Youssef EL HAMMOUMI
- **Encadré par** : Pr. Jamal EL KHAROUBI
- **Cadre** : Projet de Fin de Module — Master Science des Données et Systèmes Intelligents (SDSI — S1)
- **Périmètre** : `11 889` joueurs-saisons · `780` équipes-saisons · 8 saisons (`2017–2025`) · 5 grands championnats européens

---

## Résumé & Abstract

**Résumé (FR) — **L'évolution tactique du football professionnel moderne rend obsolète la classification traditionnelle des joueurs en postes rigides (Défenseur, Milieu, Attaquant). Les latéraux inversés, faux numéros 9 et défenseurs centraux relanceurs illustrent un continuum fonctionnel que les approches descriptives classiques ne parviennent plus à saisir. Ce projet de fin de module propose un pipeline complet d'apprentissage automatique appliqué aux données FBref/StatsBomb des cinq grands championnats européens sur huit saisons complètes (2017–2025, soit 22 929 observations brutes). Après un audit rigoureux ayant corrigé quatre anomalies critiques (dont un biais d'échelle sur les tacles par tiers et 29 variables doublement divisées), 11 889 joueurs-saisons (>= 900 minutes, gardiens exclus) sont représentés par 36 indicateurs tactiques Per 90 répartis en cinq piliers équilibrés. Une Analyse en Composantes Principales (PCA) réduit l'espace à 7 dimensions orthogonales (77,42 % de variance, convergence exacte du critère de Kaiser et de l'Analyse Parallèle de Horn). Un modèle de mélange gaussien (GMM, covariance libre, K* = 9) fait émerger neuf rôles tactiques précis et identifie 2 705 profils hybrides (22,75 %) via l'entropie de Shannon. La cohérence de cette taxonomie est confirmée par validation croisée stratifiée 5-fold (HistGradientBoosting : 91,48 % d'Accuracy globale, 97,71 % sur les profils purs, Kappa de Cohen = 0,9023). Au niveau macro, 780 équipes-saisons sont segmentées en cinq philosophies de jeu par K-Means (Davies-Bouldin = 1,1013). Enfin, un moteur de recommandation décisionnel (Tactical Fit) relie les deux axes pour recommander à chaque équipe les recrues compatibles avec son ADN collectif, le tout déployé au sein d'une application Web interactive Spatial 3D (FastAPI + Three.js + Plotly).

**Abstract (EN) — **Modern football tactics have outgrown static positional labels (DF, MF, FW). This Master SDSI module project designs an end-to-end Machine Learning framework over eight complete seasons of Europe's Top 5 leagues (2017–2025, 11,889 outfield player-seasons and 780 team-seasons). Following a thorough data audit that resolved scale biases and collinearity across 168 raw metrics, we curate 36 non-redundant Per-90 tactical features compressed via PCA into 7 statistically significant axes (77.42% variance, Kaiser and Horn Parallel Analysis agreement). Full-covariance Gaussian Mixture Models (K* = 9) uncover nine tactical roles and quantify 2,705 hybrid profiles (22.75%) through posterior probabilities and normalized Shannon entropy. Supervised 5-fold cross-validation confirms geometric separability (HistGradientBoosting: 91.48% overall accuracy, 97.71% on pure profiles, Cohen's Kappa = 0.9023). At the macro level, K-Means identifies five collective playing philosophies (K* = 5) and tracks club trajectories from 2017 to 2025. Bridging micro and macro analyses, a kernel-weighted Tactical Fit engine recommends compatible signings for any team, served through a production FastAPI backend and a Three.js/Plotly 3D web interface.

**Mots-clés : **Football Analytics · Apprentissage Non Supervisé · PCA · Analyse Parallèle de Horn · Gaussian Mixture Models (GMM) · Profils Hybrides · K-Means · Validation Croisée 5-fold · Moteur de Recrutement (Tactical Fit) · FastAPI · Spatial 3D.

### Plan du Rapport

| Section | Intitulé du Chapitre |
| --- | --- |
| Chapitre 1 | Introduction, Contexte & Problématique |
| Chapitre 2 | Exploration, Audit Critique & Ingénierie des Données (Phase 1) |
| Chapitre 3 | Réduction de Dimension par PCA & Interprétation des Axes (Phase 2) |
| Chapitre 4 | Clustering Probabiliste des Joueurs (GMM) & Profils Hybrides (Phase 3) |
| Chapitre 5 | Validation Croisée Supervisée (5-fold CV) & Feature Importance (Phase 4) |
| Chapitre 6 | Macro-Analyse des Styles d'Équipes (K-Means) & Trajectoires 2017–2025 (Phase 5A) |
| Chapitre 7 | Moteur de Recrutement & Adéquation Tactique Joueur ↔ Équipe (Phase 5B) |
| Chapitre 8 | Architecture Logicielle Modulaire & Application Web Spatial 3D (Phase 6) |
| Chapitre 9 | Discussion, Limites Scientifiques & Perspectives |
| Chapitre 10 | Conclusion Générale, Bibliographie & Annexes |

## Chapitre 1 — Introduction, Contexte & Problématique

### 1.1 Essor de la Data Science dans le football contemporain

Au cours de la dernière décennie, le football de haut niveau a connu une révolution analytique portée par la disponibilité massive de données événementielles (StatsBomb, Opta, FBref) et de suivi optique. Les cellules de recrutement et les staffs techniques des cinq grands championnats européens (Premier League, La Liga, Serie A, Bundesliga, Ligue 1) ne s'appuient plus uniquement sur l'observation subjective : ils modélisent quantitativement la création de danger (Expected Goals xG, Expected Assisted Goals xAG, Shot-Creating Actions SCA), la progression du ballon (passes et conduites progressives) et l'intensité défensive par zone du terrain.

### 1.2 Limites des postes traditionnels & formulation de la problématique

Malgré cette richesse statistique, les bases de données publiques continuent de décrire les joueurs par des étiquettes de postes génériques (DF, MF, FW). Or, deux joueurs partageant l'étiquette « DF » peuvent exercer des métiers radicalement opposés : un défenseur central stoppeur de bloc bas focalisé sur les dégagements et duels aériens n'a presque rien en commun avec un latéral créateur comme Achraf Hakimi ou Trent Alexander-Arnold, dont le volume de création offensive rivalise avec celui des meilleurs meneurs de jeu. De plus, un joueur moderne est fréquemment hybride (par exemple un milieu à la fois régisseur profond et créateur avancé comme Rodri).

Ce projet répond donc à une triple problématique opérationnelle et scientifique :

- **Axe 1 (Micro-analyse — Profilage probabiliste) : **Comment faire émerger automatiquement, sans supervision préalable, les rôles tactiques réels des joueurs du Top 5 européen et quantifier rigoureusement les profils hybrides ?
- **Axe 2 (Macro-analyse — Philosophies collectives) : **Comment agréger ces performances individuelles pour caractériser objectivement l'identité tactique de 780 équipes-saisons et suivre l'évolution stratégique des grands clubs entre 2017 et 2025 ?
- **Axe 3 (Décisionnel — Recrutement Tactical Fit & Web 3D) : **Comment relier les rôles individuels aux styles collectifs pour recommander à chaque club les joueurs les plus compatibles avec sa philosophie de jeu, dans une interface interactive 3D moderne ?

### 1.3 Synthèse de la démarche comparative (3 Objectifs × Benchmarking Multi-Algorithmes)

Pour garantir une sélection rigoureuse et exempte d'a priori, chacun des trois objectifs du projet fait l'objet d'une compétition quantitative entre plusieurs familles d'algorithmes de Machine Learning :

| Objectif du Projet | Algorithmes ML comparés | Meilleur Algorithme retenu & Preuve |
| --- | --- | --- |
| Objectif 1 : Statistiques → Poste / Rôle Tactique | Clustering : GMM (full/diag/tied), K-Means, CAH Ward
Supervisé : HistGB, LogReg, ExtraTrees, RandomForest | GMM Full (K=9, BIC optimal, 2 705 hybrides) &
HistGradientBoosting (91,48 % CV ; 97,71 % purs) |
| Objectif 2 : Détection du Style de Jeu d'Équipe | K-Means, Spectral Clustering, GMM (full), CAH (Ward), BIRCH (sur 780 équipes-saisons, K*=5) | K-Means (Score 99,3/100 ; DB = 1,1013 ;
Stabilité Bootstrap ARI = 0,9115) |
| Objectif 3 : Adéquation Joueur ↔ Équipe (Tactical Fit) | LogisticRegression, HistGradientBoosting, Hybride, RandomForest, Kernel 36D, k-NN Cosinus, Mahalanobis | LogisticRegression Style-Affinity (ROC-AUC 0,8200 ;
Precision@10 = 70,0 % ; NDCG@10 = 0,7079) |

## Chapitre 2 — Données, Audit Critique & Ingénierie des Variables

### 2.1 Présentation du dataset brut et règles de filtrage

Le jeu de données source (Top5_League_Players_2017to2024_dataset.csv, encodage utf-8-sig, séparateur point-virgule, virgules décimales européennes) rassemble 22 929 lignes et 178 colonnes couvrant 8 saisons complètes (de 2017-18 à 2024-25) à travers les cinq grands championnats européens. Afin de garantir la fiabilité statistique des ratios ramenés à 90 minutes (Per 90), deux filtres stricts sont appliqués :

- **Seuil minimal de temps de jeu (>= 900 minutes) : **Équivalent à 10 matchs complets, ce seuil élimine 10 081 joueurs-saisons à faible temps de jeu dont les statistiques Per 90 souffrent d'une variance extrême, laissant 12 848 lignes.
- **Exclusion des gardiens de but (GK) : **959 gardiens sont écartés car le dataset FBref standard ne contient aucune variable spécifique au poste de gardien (arrêts, Save%, PSxG). Leur maintien introduirait un cluster trivial écrasant la variance de la PCA.

L'échantillon final retenu comprend exactement 11 889 joueurs-saisons (0 doublon exact) et 780 équipes-saisons réparties équitablement entre La Liga (2 505), Serie A (2 494), Premier League (2 449), Ligue 1 (2 332) et Bundesliga (2 109).

### 2.2 Audit critique : les 4 anomalies majeures détectées et corrigées

Une première préparation automatisée portant sur 168 variables numériques a fait l'objet d'un audit statistique approfondi en Phase 1. Cet audit a révélé quatre défauts critiques qui auraient compromis la validité des modèles s'ils n'avaient pas été corrigés avant toute modélisation :

| Anomalie détectée | Constat empirique | Impact & Correction appliquée |
| --- | --- | --- |
| A. Bug d'échelle Équipes (Tackles_* 3rd) | Colonnes mappées en totaux bruts saison (médiane 4,0 / 12,0 / 15,0) au lieu de Tkl_* 3rd_p90 (0,18 / 0,59 / 0,76). | Distorsion jusqu'à 1,41 Z-score ; biais COVID Ligue 1 19-20 (28 journées) : Pressing moyen passé de -0,702 à -0,092 après correction. |
| B. Double division par 90s (29 variables) | 29 variables déjà exprimées en Per 90 ou en moyennes (Per 90 Minutes_*, SCA90, GCA90, Standard_Dist, npxG/Sh, 90s_) divisées une seconde fois. | Injection de bruit corrélé à 1/minutes ; corrigée par spécification explicite (is_rate = True/False) dans src/config.py. |
| C. Colinéarité massive & doublons FBref | 23 paires |r| >= 0,99 (dont 17 doublons exacts r = 1,0000 entre tables FBref) et 33 paires dans [0,95 ; 0,99]. | Surpondération cachée dans la PCA et dilution de la Silhouette (0,1287 sur 168 vars -> 0,1934 après sélection). |
| D. Risque de feature leakage métier | Présence de variables de temps de jeu (MP, Starts, Subs) et de succès collectif (Team Success_PPM, +/-, onG). | Exclusion totale pour regrouper les joueurs par rôle tactique pur et non par statut de titulaire ou classement du club. |

### 2.3 Sélection des 36 variables tactiques & pipeline de prétraitement

À l'issue de cet audit, un ensemble parcimonieux et équilibré de 36 variables tactiques (toutes en Per 90 ou en pourcentages purs, 0 doublon, 0 paire |r| >= 0,95, corrélation maximale |r| = 0,9089, taux de valeurs manquantes brutes < 0,87 %) a été structuré en cinq piliers métiers :

| Pilier Tactique | Nb | Variables retenues (Per 90 ou %) |
| --- | --- | --- |
| Création & Finition | 7 | npxG, xAG, Tirs, % Tirs cadrés, Actions menant à un tir (SCA), Passes dans la surface, Centres dans la surface |
| Progression & Percussion | 7 | Conduites progressives, Passes progressives, Réceptions progressives, Conduites dans le dernier tiers, Conduites dans la surface, Dribbles tentés, % Dribbles réussis |
| Passes & Distribution | 8 | Passes réussies, % Précision des passes, Passes longues tentées, % Précision passes longues, Passes dans le dernier tiers, Centres, Renversements de jeu, Passes en profondeur |
| Occupation Spatiale (Touches) | 4 | Touches tiers défensif, Touches tiers médian, Touches tiers offensif, Touches surface adverse |
| Activité Défensive & Duels | 10 | Tacles tiers défensif, Tacles tiers médian, Tacles tiers offensif, % Tacles réussis vs dribbleurs, Interceptions, Blocs défensifs, Dégagements, Récupérations de balle, Duels aériens gagnés, % Duels aériens gagnés |

Pour éviter tout train/serve skew lors de l'inférence temps réel dans l'application FastAPI, le prétraitement est encapsulé dans un Pipeline scikit-learn sérialisé (models/preprocessing_pipeline.joblib) comprenant : (1) SimpleImputer(strategy='median'), (2) QuantileWinsorizer aux quantiles 0,5 % et 99,5 % (3 281 cellules écrêtées sur 428 004, soit 0,77 %, protégeant la PCA et les GMM contre les valeurs aberrantes extrêmes), et (3) StandardScaler (moyenne nulle à 1,13e-17 près et écart-type unitaire exact).

## Chapitre 3 — Réduction de Dimension par PCA & Interprétation

### 3.1 Justification mathématique et choix du nombre de composantes

L'application d'une Analyse en Composantes Principales (PCA) préalablement au clustering GMM répond à une double contrainte : décorréler les 36 variables dans une base orthogonale et maîtriser la complexité paramétrique des matrices de covariance libres (full). En dimension d, chaque composante gaussienne estime d(d+1)/2 paramètres de covariance : réduire l'espace de d = 36 (666 paramètres par cluster) à d* = 7 (28 paramètres par cluster) réduit de 95,8 % le nombre de paramètres de covariance à estimer et stabilise drastiquement le critère BIC.

Plutôt qu'un seuil arbitraire, la dimension optimale d* est déterminée par la confrontation du critère de Kaiser (valeur propre λ_k > 1) et de l'Analyse Parallèle de Horn (100 simulations Monte Carlo de matrices gaussiennes aléatoires de taille 11 889 × 36 au 95e percentile). Les deux critères convergent exactement vers d* = 7 composantes, capturant 77,42 % de la variance totale (compression de 80,6 %), dont 61,73 % sur le trièdre 3D (PC1, PC2, PC3).

| Axe | Valeur propre (λ) | Seuil Horn (95 %) | Variance (%) | Cumul (%) | Décision |
| --- | --- | --- | --- | --- | --- |
| PC1 | 13.0111 | 1.1178 | 36.14 % | 36.14 % | Retenue |
| PC2 | 6.3348 | 1.1040 | 17.60 % | 53.73 % | Retenue |
| PC3 | 2.8786 | 1.0930 | 8.00 % | 61.73 % | Retenue |
| PC4 | 1.8880 | 1.0838 | 5.24 % | 66.97 % | Retenue |
| PC5 | 1.4695 | 1.0788 | 4.08 % | 71.06 % | Retenue |
| PC6 | 1.2148 | 1.0726 | 3.37 % | 74.43 % | Retenue |
| PC7 | 1.0783 | 1.0646 | 3.00 % | 77.42 % | Retenue |
| PC8 | 0.8634 | 1.0586 | 2.40 % | 79.82 % | Écartée (bruit) |
| PC9 | 0.7841 | 1.0528 | 2.18 % | 82.00 % | Écartée (bruit) |
| PC10 | 0.7125 | 1.0471 | 1.98 % | 83.98 % | Écartée (bruit) |

![Figure 1 — Scree Plot, critère de Kaiser (λ = 1), Analyse Parallèle de Horn (95e percentile) et variance cumulée (d* = 7).](figures/fig01_pca_scree_variance.png)
*Figure 1 — Scree Plot, critère de Kaiser (λ = 1), Analyse Parallèle de Horn (95e percentile) et variance cumulée (d* = 7).*

### 3.2 Interprétation footballistique des quatre premiers axes (Loadings)

L'analyse des loadings (corrélations entre variables d'origine et axes principaux) révèle une géométrie remarquablement fidèle à la réalité du terrain :

- **PC1 (36,14 %, λ = 13,01) — Hauteur sur le terrain : **Oppose la défense basse (Touches tiers défensif -0,86, Dégagements -0,77, Interceptions -0,68) à la présence offensive et la finition (Réceptions progressives +0,91, Touches tiers offensif +0,86, Surface adverse +0,84, Tirs +0,80).
- **PC2 (17,60 %, λ = 6,33) — Construction & Contrôle vs Finition directe : **Oppose les finisseurs et joueurs de duels aériens (Duels aériens gagnés -0,51, npxG -0,37) aux organisateurs et métronomes (Passes progressives +0,88, Passes dernier tiers +0,78, Touches tiers médian +0,72, Passes réussies +0,68).
- **PC3 (8,00 %, λ = 2,88) — Couloirs & Centres vs Axe Central précis : **Sépare nettement les spécialistes de couloir (Centres surface -0,65, Centres -0,54, Tacles tiers défensif -0,43) des joueurs axiaux à haute sécurité de passe (% Précision passes longues +0,73, % Précision globale +0,45).
- **PC4 (5,24 %, λ = 1,89) — Pressing & Harcèlement vs Jeu Long : **Distingue les milieux récupérateurs agressifs (Tacles tiers médian +0,69, Tacles tiers offensif +0,51, Blocs +0,44) des relanceurs longs (Passes longues tentées -0,45, Renversements -0,34).

![Figure 2 — Interprétation métier des quatre premiers axes principaux via les loadings positifs et négatifs.](figures/fig02_pca_loadings_pc1_pc4.png)
*Figure 2 — Interprétation métier des quatre premiers axes principaux via les loadings positifs et négatifs.*

![Figure 3 — Projection 2D (PC1 × PC2) des 11 889 joueurs colorée a posteriori par poste primaire FBref et cercle de corrélation.](figures/fig03_pca_projection_positions.png)
*Figure 3 — Projection 2D (PC1 × PC2) des 11 889 joueurs colorée a posteriori par poste primaire FBref et cercle de corrélation.*

> **Validation qualitative sur joueurs emblématiques** — Sans utiliser l'étiquette de poste, la PCA positionne Lionel Messi 20-21 en ultra-offensif créateur (PC1=+9,37, PC2=+5,67), Erling Haaland 23-24 en pur finisseur de surface (PC1=+4,14, PC2=-5,63), Rodri 23-24 en régisseur axial absolu (PC2=+7,70, PC3=+5,01), Álex Grimaldo 23-24 sur le pôle couloir/centres (PC3=-1,73), Virgil van Dijk 23-24 en défense basse axiale (PC1=-5,20) et N'Golo Kanté 20-21 au sommet de l'axe pressing/harcèlement (PC4=+3,16).

## Chapitre 4 — Clustering Probabiliste (GMM) & Profils Hybrides

### 4.1 Modèle de mélange gaussien (EM, BIC) et benchmark comparatif

Contrairement à K-Means qui impose des partitions dures et sphériques (cellules de Voronoï), un Gaussian Mixture Model (GMM) modélise la densité de probabilité dans l'espace PCA 7D comme une combinaison pondérée de K lois normales multivariées N(μ_k, Σ_k), estimées par l'algorithme Espérance-Maximisation (EM). Une recherche sur grille de 27 modèles (covariance_type ∈ {full, diag, tied} × K ∈ [4, 12], n_init = 5, reg_covar = 1e-5, random_state = 42) a été menée et confrontée à K-Means et à la Classification Ascendante Hiérarchique (CAH de Ward).

```text
BIC = -2 · ln(L) + p · ln(N)     |     H_norm(x) = - [ Σ_k P(c_k | x) · ln P(c_k | x) ] / ln(K) ∈ [0, 1]
```

Les résultats démontrent la supériorité nette de la covariance libre (full), qui surclasse diag et tied de 9 800 à 11 100 points de BIC sur toute la plage — confirmant que les rôles tactiques présentent des formes ellipsoïdales et des dispersions distinctes. Le choix de K* = 9 s'impose par le principe de parcimonie : entre K = 8 (BIC = 285 264,4) et K = 9 (BIC = 284 945,7), le BIC chute brusquement de -318,7 points — c'est précisément à ce palier que le modèle sépare les Métronomes / Registas (Vitinha, Verratti, Parejo) des Meneurs / Créateurs Avancés & Pistons (De Bruyne, Ødegaard, Hakimi, Alexander-Arnold). À K = 9, 98,9 % de la baisse totale du BIC avant le plateau (K=10..11) et la remontée (K=12) est déjà acquise.

| Algorithme (K = 9) | BIC (↓) | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | Probabilités / Hybrides |
| --- | --- | --- | --- | --- | --- |
| GMM (full) — Retenu | 284945.7 | 0.1757 | 1.7164 | 2750.5 | Oui (22,75 % hybrides) |
| K-Means (n_init=20) | — | 0.2006 | 1.4934 | 3221.8 | Non (partition dure) |
| CAH (Ward) | — | 0.1546 | 1.6891 | 2719.6 | Non (partition dure) |

La concordance inter-algorithmes mesurée par l'indice de Rand ajusté (ARI) à K = 9 confirme la robustesse de la structure sous-jacente : ARI(GMM, K-Means) = 0.6256, ARI(GMM, Ward) = 0.5722. Bien que K-Means obtienne mécaniquement une Silhouette euclidienne légèrement supérieure (0,2006 vs 0,1757) parce qu'il optimise la variance sphérique, seul le GMM capture la géométrie ellipsoïdale et quantifie les profils hybrides.

![Figure 4 — Grille de sélection BIC des 27 modèles GMM (full, diag, tied) et benchmark GMM vs K-Means vs CAH Ward.](figures/fig04_gmm_bic_benchmark.png)
*Figure 4 — Grille de sélection BIC des 27 modèles GMM (full, diag, tied) et benchmark GMM vs K-Means vs CAH Ward.*

### 4.2 Taxonomie des 9 rôles tactiques découverts

| ID | Rôle Tactique (vérifié sur Z-scores) | Effectif | Part | Pureté (p1) | Hybrides |
| --- | --- | --- | --- | --- | --- |
| C1 | Défenseur Central Stoppeur | 1 772 | 14.9 % | 88.0 % | 15.0 % |
| C8 | Défenseur Central Relanceur | 845 | 7.1 % | 83.0 % | 28.3 % |
| C0 | Latéral Défensif & Couloir | 2 063 | 17.4 % | 89.9 % | 12.4 % |
| C7 | Meneur / Créateur Avancé (N°10 & Piston) | 768 | 6.5 % | 78.7 % | 38.0 % |
| C4 | Sentinelle / Récupérateur | 1 574 | 13.2 % | 83.6 % | 22.3 % |
| C5 | Métronome / Regista | 876 | 7.4 % | 80.6 % | 29.6 % |
| C6 | Milieu Offensif / Ailier de Liaison | 1 878 | 15.8 % | 76.9 % | 34.6 % |
| C3 | Ailier Percutant / Créateur Élite | 773 | 6.5 % | 80.1 % | 35.3 % |
| C2 | Buteur / Pivot de Surface | 1 340 | 11.3 % | 92.6 % | 9.0 % |

![Figure 5 — Empreintes tactiques comparatives (Radar Charts en Z-scores moyens) des 9 rôles découverts par le GMM.](figures/fig06_roles_radar_profiles.png)
*Figure 5 — Empreintes tactiques comparatives (Radar Charts en Z-scores moyens) des 9 rôles découverts par le GMM.*

### 4.3 Détection et analyse des profils hybrides

Un joueur est qualifié de profil hybride lorsque sa probabilité d'appartenance au rôle principal est inférieure à 75 % (p1 < 0,75) tout en présentant une composante secondaire significative d'au moins 20 % (p2 >= 0,20). Ce critère identifie 2 705 joueurs-saisons (22,75 % du Top 5 européen). Comme l'illustre la Figure 6, les rôles extrêmes (Buteur / Pivot : 9,0 % d'hybrides ; Latéral Défensif : 12,4 % ; DC Stoppeur : 15,0 %) sont très spécialisés, tandis que les zones de liaison et création (Meneur / Créateur : 38,0 % ; Ailier Percutant : 35,3 % ; Ailier / MO Liaison : 34,6 %) concentrent la fluidité tactique moderne.

![Figure 6 — Cartographie des 9 rôles tactiques dans le plan (PC1, PC2) et carte thermique de l'entropie hybride (2 705 joueurs).](figures/fig05_player_roles_pca_hybrid.png)
*Figure 6 — Cartographie des 9 rôles tactiques dans le plan (PC1, PC2) et carte thermique de l'entropie hybride (2 705 joueurs).*

| Joueur | Club (Saison) | FBref | Rôle Principal (p1) | Rôle Secondaire (p2) | Statut |
| --- | --- | --- | --- | --- | --- |
| Kylian Mbappé | Real Madrid (2024-25) | FW | Ailier Percutant / Créateur Élite (100.0 %) | Milieu Offensif / Ailier de Liaison (0.0 %) | Pur |
| Erling Haaland | Manchester City (2023-24) | FW | Buteur / Pivot de Surface (99.2 %) | Ailier Percutant / Créateur Élite (0.8 %) | Pur |
| Vitinha | Paris S-G (2024-25) | MF | Métronome / Regista (98.3 %) | Meneur / Créateur Avancé (N°10 & Piston) (1.7 %) | Pur |
| Virgil van Dijk | Liverpool (2024-25) | DF | Défenseur Central Relanceur (99.5 %) | Défenseur Central Stoppeur (0.5 %) | Pur |
| Rodri | Manchester City (2023-24) | MF | Meneur / Créateur Avancé (N°10 & Piston) (64.3 %) | Métronome / Regista (35.7 %) | Hybride |
| Antoine Griezmann | Atlético Madrid (2024-25) | FW,MF | Milieu Offensif / Ailier de Liaison (50.1 %) | Meneur / Créateur Avancé (N°10 & Piston) (42.3 %) | Hybride |
| Joško Gvardiol | Manchester City (2023-24) | DF | Métronome / Regista (45.9 %) | Meneur / Créateur Avancé (N°10 & Piston) (33.3 %) | Hybride |
| Jurriën Timber | Arsenal (2024-25) | DF | Sentinelle / Récupérateur (38.4 %) | Latéral Défensif & Couloir (33.0 %) | Hybride |
| Jules Koundé | Barcelona (2024-25) | DF | Latéral Défensif & Couloir (52.9 %) | Meneur / Créateur Avancé (N°10 & Piston) (45.1 %) | Hybride |
| Pablo Barrios | Atlético Madrid (2024-25) | MF | Métronome / Regista (54.8 %) | Sentinelle / Récupérateur (36.1 %) | Hybride |

![Figure 7 — Études de cas GMM : comparaison des distributions de probabilités entre profils purs et profils hybrides réels.](figures/fig13_hybrid_case_studies.png)
*Figure 7 — Études de cas GMM : comparaison des distributions de probabilités entre profils purs et profils hybrides réels.*

## Chapitre 5 — Validation Croisée Supervisée & Feature Importance

### 5.1 Protocole 5-fold Stratified CV sans fuite de données

Afin d'évaluer rigoureusement la séparabilité géométrique et la reproductibilité des 9 rôles découverts, quatre familles de classifieurs supervisés (LogisticRegression dans un Pipeline avec StandardScaler intra-fold, RandomForestClassifier, ExtraTreesClassifier et HistGradientBoostingClassifier) sont entraînés directement sur les 36 variables tactiques brutes (sans utiliser les composantes PCA) en validation croisée stratifiée 5-fold (random_state = 42). Aucune information des folds de validation ne fuit vers l'entraînement.

| Classifieur (5-fold CV) | Accuracy (μ ± σ) | Macro-F1 | Kappa | Log-Loss | Acc. Purs | Acc. Hybrides |
| --- | --- | --- | --- | --- | --- | --- |
| HistGradientBoosting | 91.48 % ± 0.37 % | 90.32 % | 0.9023 | 0.3309 | 97.71 % | 70.31 % |
| LogisticRegression | 90.02 % ± 0.56 % | 88.42 % | 0.8856 | 0.2619 | 96.81 % | 66.95 % |
| ExtraTrees | 89.35 % ± 0.50 % | 87.50 % | 0.8777 | 0.4022 | 96.06 % | 66.58 % |
| RandomForest | 88.59 % ± 0.50 % | 86.96 % | 0.8692 | 0.3769 | 95.59 % | 64.84 % |

Les résultats confirment de manière éclatante la solidité des 9 rôles : HistGradientBoosting atteint 91,48 % ± 0,37 % d'Accuracy hors-échantillon (Macro-F1 = 90,32 %, Cohen's Kappa = 0,9023, soit un accord « quasi parfait » selon Landis & Koch). Fait remarquable : sur les 9 184 joueurs purs, l'Accuracy grimpe à 97,71 %, contre 70,31 % sur les 2 705 profils hybrides situés par construction sur les frontières de décision. La matrice de confusion montre un taux de confusion exactement nul (0,0 %) entre rôles tactiquement opposés, les rares erreurs se concentrant entre rôles immédiatement adjacents (DC Relanceur ↔ DC Stoppeur, Ailier Percutant → Ailier Liaison, Métronome → Sentinelle).

![Figure 8 — Benchmark en validation croisée stratifiée 5-fold des 4 classifieurs et matrice de confusion normalisée (HistGradientBoosting).](figures/fig07_cv_benchmark_confusion.png)
*Figure 8 — Benchmark en validation croisée stratifiée 5-fold des 4 classifieurs et matrice de confusion normalisée (HistGradientBoosting).*

### 5.2 Hiérarchie des variables discriminantes et équilibre des 5 piliers

L'extraction croisée de la Permutation Importance (évaluée sur le fold de validation, non biaisée par la corrélation) et de l'importance intrinsèque Random Forest (MDI) montre que l'occupation spatiale (Touches tiers défensif : +7,70 pts d'Accuracy perdue si permutée ; Touches tiers offensif : +2,55 pts), la nature des passes (Centres : +2,88 pts ; Passes dans la surface : +2,66 pts ; Passes longues : +2,58 pts) et la zone de pressing (Tacles tiers médian : +1,95 pts) structurent prioritairement la différenciation des rôles. Surtout, les 5 piliers contribuent de façon remarquablement équilibrée : Occupation Spatiale (23,53 %), Passes & Distribution (20,94 %), Progression & Percussion (19,86 %), Création & Finition (18,58 %) et Activité Défensive & Duels (17,09 %).

![Figure 9 — Top 15 variables les plus discriminantes (Permutation Importance vs Random Forest MDI), colorées par pilier tactique.](figures/fig08_feature_importance.png)
*Figure 9 — Top 15 variables les plus discriminantes (Permutation Importance vs Random Forest MDI), colorées par pilier tactique.*

## Chapitre 6 — Macro-Analyse des Styles d'Équipes & Trajectoires

### 6.1 Construction validée des 3 indices composites (780 équipes-saisons)

Pour chaque paire (Équipe × Saison), les statistiques individuelles Per 90 sont agrégées par moyenne pondérée par les minutes jouées, puis combinées en trois indices composites standardisés Z-score (corrigés sur les vrais Tkl_* 3rd_p90) : Indice de Possession (0,45 Passes réussies + 0,30 % Précision + 0,25 Touches), Indice de Verticalité / Jeu Direct (0,55 Part de jeu long + 0,25 Passes longues + 0,20 Centres) et Indice de Pressing Haut (0,55 Tacles tiers offensif + 0,30 Ratio de pressing haut + 0,15 Tacles tiers médian). Leurs corrélations valident pleinement leur sens footballistique : r(Possession, Verticalité) = -0,571, r(Possession, Pressing Haut) = +0,453 et r(Verticalité, Pressing Haut) = -0,231.

### 6.2 Benchmark de 5 algorithmes de clustering (K* = 5) et trajectoires 2017–2025

Avant de retenir K-Means, cinq algorithmes de clustering (K-Means, Spectral Clustering, GMM full, CAH Ward et BIRCH) ont été comparés sur les 780 équipes-saisons à K* = 5 (sélectionné par le coude d'inertie et le minimum local Davies-Bouldin = 1,1013) selon quatre critères : Silhouette, Davies-Bouldin, Calinski-Harabasz et Stabilité Bootstrap (ARI moyen sur 15 sous-échantillons aléatoires de 80 % des clubs) :

| Algorithme (K* = 5) | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | Stabilité ARI (↑) | Score Global |
| --- | --- | --- | --- | --- | --- |
| K-Means | 0.2599 | 1.1013 | 384.0 | 0.9115 | 99.3 / 100 |
| Spectral | 0.2613 | 1.1101 | 375.6 | 0.8507 | 95.3 / 100 |
| GMM (full) | 0.2280 | 1.2088 | 319.1 | 0.6406 | 49.5 / 100 |
| CAH (Ward) | 0.2107 | 1.3167 | 309.6 | 0.4429 | 19.1 / 100 |
| BIRCH | 0.2020 | 1.2571 | 262.9 | 0.2618 | 6.9 / 100 |

K-Means s'impose nettement (Score 99,3/100) grâce au meilleur indice de Davies-Bouldin (1,1013), au meilleur Calinski-Harabasz (384,0) et surtout à une stabilité Bootstrap exceptionnelle (ARI = 0,9115 contre 0,6406 pour GMM et 0,4429 pour CAH Ward). Ce contraste illustre un principe clé de la Data Science : les rôles joueurs en 7D PCA sont anisotropes (d'où la victoire de GMM full en Objectif 1), tandis que les philosophies d'équipes en 3D sont compactes et convexes (d'où la victoire de K-Means en Objectif 2).

| ID | Philosophie d'Équipe | Nb | Part | Possession | Verticalité | Pressing |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | Domination Totale (Possession & Pressing Haut) | 127 | 16.3 % | +1.53 | -0.85 | +1.32 |
| S4 | Contrôle Patient & Bloc Médian | 186 | 23.9 % | +0.43 | -0.81 | -0.18 |
| S2 | Gegenpressing & Transitions Directes | 160 | 20.5 % | -0.27 | +0.36 | +0.66 |
| S0 | Bloc Bas Compact & Attentiste | 181 | 23.2 % | -0.53 | +0.11 | -1.02 |
| S3 | Jeu Direct & Transitions Longues | 126 | 16.1 % | -1.08 | +1.45 | -0.43 |

![Figure 10 — Sélection de K* = 5 (Coude, Silhouette, Davies-Bouldin) et benchmark de 5 algorithmes sur 780 équipes-saisons.](figures/fig09_team_kmeans_selection.png)
*Figure 10 — Sélection de K* = 5 (Coude, Silhouette, Davies-Bouldin) et benchmark de 5 algorithmes sur 780 équipes-saisons.*

L'analyse longitudinale sur huit saisons (2017-18 → 2024-25) capture avec précision les révolutions tactiques majeures du football européen : l'explosion du pressing haut d'Arsenal sous Mikel Arteta (de +0,30 en 2017-18 à +2,70 en 2024-25), la bascule du Bayer Leverkusen de Xabi Alonso vers la Domination Totale (Possession +2,61, Pressing +1,00 lors de la saison invaincue 2023-24), l'apogée du Paris S-G de Luis Enrique en 2024-25 (record du dataset combinant Possession +3,08 et Pressing Haut +2,81), et la mutation progressive de l'Atlético Madrid vers un Contrôle Patient plus posé (Possession de +0,06 à +0,93).

![Figure 11 — Cartographie des 780 équipes-saisons (5 philosophies K-Means) et trajectoires emblématiques 2017–2025.](figures/fig10_team_styles_trajectories.png)
*Figure 11 — Cartographie des 780 équipes-saisons (5 philosophies K-Means) et trajectoires emblématiques 2017–2025.*

### 6.3 Pont Micro ↔ Macro : composition en rôles selon la philosophie d'équipe

Le croisement pondéré par minutes entre les 9 rôles GMM (Axe 1) et les 5 philosophies K-Means (Axe 2) fournit la preuve quantitative directe qu'un système collectif dicte le recrutement individuel : les équipes de « Domination Totale (Possession & Pressing Haut) » sur-représentent massivement les Ailiers Percutants (Lift ×2,67), les Meneurs / Créateurs (×2,45), les DC Relanceurs (×2,15) et les Métronomes (×1,62), tout en divisant presque par trois leur recours aux DC Stoppeurs (×0,38). Symétriquement, les équipes de « Jeu Direct & Transitions Longues » s'appuient fortement sur les Buteurs / Pivots (×1,28), Sentinelles (×1,20) et DC Stoppeurs (×1,19).

![Figure 12 — Pont Micro ↔ Macro : part (%) et indice de sur-représentation (Lift) des 9 rôles joueurs par philosophie d'équipe.](figures/fig11_team_style_role_matrix.png)
*Figure 12 — Pont Micro ↔ Macro : part (%) et indice de sur-représentation (Lift) des 9 rôles joueurs par philosophie d'équipe.*

## Chapitre 7 — Moteur de Recrutement « Tactical Fit »

### 7.1 Formulation mathématique du prototype conditionnel et du scoring

Pour traduire cette découverte Micro ↔ Macro en outil décisionnel de recrutement, nous avons conçu le moteur TacticalFitEngine (src/tactical_fit.py). Pour toute équipe-saison cible c (coordonnées 3D v_c dans le cube Possession × Verticalité × Pressing Haut) et un rôle recherché r, le moteur construit un prototype tactique idéal μ_{c,r} ∈ R^36 en pondérant les joueurs évoluant dans le rôle r par un noyau gaussien sur la proximité stylistique de leur équipe t(i) vis-à-vis du club c :

```text
w_i = Min_i · P(r | x_i) · exp( - || v_{t(i)} - v_c ||^2 / (2 · σ^2) )     (σ = 0,85)
```

```text
Tactical_Fit(j → c, r) = 0,50 · S_style(x_j, μ_{c,r}) + 0,30 · S_rôle(P(r | x_j)) + 0,20 · S_ADN(j, c)
```

La composante S_style combine similarité cosinus et proximité gaussienne RBF dans l'espace 36D pondéré par la Feature Importance Random Forest (Phase 4) ; S_rôle valorise la probabilité a posteriori GMM (incluant les profils hybrides pertinents) ; S_ADN vérifie l'alignement de l'empreinte individuelle (volume de passes, jeu long, pressing) avec les exigences collectives du club. Chaque recommandation est accompagnée automatiquement de ses 3 points forts d'adéquation et de ses 2 points de vigilance.

### 7.2 Validation métier sur cinq scénarios de recrutement réels

| Club Cible | Style K-Means | Rôle Recherché | Top 3 Recrues Compatibles (Score Tactical Fit) |
| --- | --- | --- | --- |
| Arsenal (2024-25) | Possession & Pressing | Métronome / Regista | Marc Casado (20a, 93.9%) · João Neves (19a, 92.7%) · Aleksandar Pavlovic (20a, 92.4%) |
| Manchester City (2024-25) | Possession & Pressing | Ailier Percutant / Créateur Élite | Amad Diallo (22a, 94.7%) · Lamine Yamal (17a, 94.3%) · Bradley Barcola (21a, 93.5%) |
| Atlético Madrid (2024-25) | Contrôle Patient | Sentinelle / Récupérateur | Arthur Vermeeren (19a, 93.1%) · Fran Beltrán (25a, 92.8%) · Hugo Larsson (20a, 92.8%) |
| Paris S-G (2024-25) | Possession & Pressing | Défenseur Central Relanceur | Leonardo Balerdi (25a, 96.3%) · Dayot Upamecano (25a, 95.7%) · Alexsandro Ribeiro (24a, 95.1%) |
| Leverkusen (2023-24) | Possession & Pressing | Meneur / Créateur Avancé | Achraf Hakimi (24a, 94.3%) · Jude Bellingham (20a, 93.3%) · Federico Valverde (25a, 92.6%) |

La pertinence footballistique de ces recommandations est saisissante : pour le PSG de Luis Enrique (DC Relanceur U25), le moteur identifie Leonardo Balerdi (96,3 %), Dayot Upamecano (95,7 %), Alexsandro Ribeiro (95,1 %) et Pau Cubarsí (17 ans, 95,0 %) ; pour Arsenal (Métronome U26), Marc Casadó (93,9 %), João Neves (92,7 %) et Aleksandar Pavlović (92,4 %) ; et pour l'Atlético Madrid (Sentinelle U26), le #1 recommandé est Arthur Vermeeren (93,1 %), joueur qui appartenait précisément à l'Atlético Madrid lors de son prêt à Leipzig !

![Figure 13 — Vitrine du moteur Tactical Fit : décomposition des scores (Style/Rôle/ADN) et superposition Radar #1 Marc Casadó vs Prototype Arsenal.](figures/fig12_tactical_fit_showcase.png)
*Figure 13 — Vitrine du moteur Tactical Fit : décomposition des scores (Style/Rôle/ADN) et superposition Radar #1 Marc Casadó vs Prototype Arsenal.*

### 7.3 Benchmark comparatif de 7 algorithmes ML pour l'Objectif 3 (5-fold GroupKFold)

Afin d'évaluer objectivement la capacité à prédire la compatibilité d'un joueur avec le style d'une équipe jamais vue, nous avons conçu un protocole rigoureux en 5-fold GroupKFold groupé par club (Squad — zéro fuite de données entre entraînement et test). Sept approches ML — géométriques (k-NN Cosinus, Mahalanobis), non-paramétrique (Kernel 36D pondéré par Feature Importance), supervisées (LogisticRegression, RandomForest, HistGradientBoosting) et hybride — ont été comparées au sein du MÊME rôle tactique sur ROC-AUC, Precision@10, NDCG@10 et Separation Gap :

| Algorithme (Objectif 3) | Famille | ROC-AUC (↑) | Precision@10 (↑) | NDCG@10 (↑) | Style Gap (↑) |
| --- | --- | --- | --- | --- | --- |
| LogisticRegression (Style-Affinity) | Supervisé Linéaire | 0.8200 | 70.00 % | 0.7079 | +1.266 σ |
| HistGradientBoosting (Style-Affinity) | Supervisé Boosting | 0.7977 | 63.33 % | 0.6371 | +1.128 σ |
| Hybride TacticalFit (Kernel + HGB) | Ensemble Hybride | 0.7932 | 61.78 % | 0.6300 | +1.123 σ |
| RandomForest (Style-Affinity) | Supervisé Forêts | 0.7849 | 57.78 % | 0.5921 | +1.088 σ |
| TacticalFit Kernel 36D (Noyau FI) | Non-paramétrique pondéré | 0.6528 | 40.67 % | 0.4341 | +0.491 σ |
| k-NN Cosinus (36D) | Géométrique (Baseline) | 0.6308 | 40.89 % | 0.4052 | +0.422 σ |
| Mahalanobis (Covariance 36D) | Métrique Ellipsoïdale | 0.5678 | 34.44 % | 0.3552 | +0.231 σ |

Enseignement scientifique majeur : les métriques purement géométriques non supervisées (Mahalanobis 0,5678 ; k-NN Cosinus 0,6308 ; Kernel 36D 0,6528) plafonnent à ~41 % de Precision@10 car elles traitent à égalité des traits individuels et collectifs. L'apprentissage supervisé d'une affinité de style fait bondir la performance de +29 points de Precision@10, avec une victoire nette de LogisticRegression régularisée L2 (ROC-AUC = 0,8200, Precision@10 = 70,00 %, NDCG@10 = 0,7079, temps 4,0 s), qui généralise mieux aux clubs inédits que HistGradientBoosting (0,7977) et RandomForest (0,7849) tout en évitant le sur-apprentissage.

![Figure 14 — Benchmark de 7 algorithmes ML pour l'Objectif 3 (Tactical Fit) en 5-fold GroupKFold par club (ROC-AUC, NDCG@10, Precision@10).](figures/fig14_tactical_fit_ml_benchmark.png)
*Figure 14 — Benchmark de 7 algorithmes ML pour l'Objectif 3 (Tactical Fit) en 5-fold GroupKFold par club (ROC-AUC, NDCG@10, Precision@10).*

### 7.4 Enrichissement Multi-Sources FBref × Transfermarkt (730 175 lignes) & Mode Moneyball

Afin de dépasser le seul périmètre statistique FBref et de rendre le moteur de recrutement directement exploitable sous contrainte financière, notre base a été fusionnée avec le jeu de données officiel Transfermarkt (dcaribou/transfermarkt-datasets : 50 149 joueurs, 656 301 valorisations historiques 2000–2026 et 796 clubs, portant l'écosystème total à 730 175 lignes). Grâce à une résolution d'entités par nom normalisé, année de naissance (±2 ans) et historique de clubs, 97.6 % des joueurs-saisons (11 604 / 11 889) ont été appariés avec leur valorisation marchande exacte de la saison (couverture 97.56 %, médiane 8.0 M€, max 200.0 M€), leur pied fort (couverture 97.57 %), leur taille (cm) et leur sous-poste officiel Transfermarkt.

Cette fusion apporte deux gains majeurs : (1) une validation externe totalement indépendante de nos 9 rôles GMM (DC Stoppeur = 97 % Centre-Back, DC Relanceur = 89 % Centre-Back, Buteur/Pivot = 91 % Centre-Forward, Sentinelle = 93 % MDC/MC, Métronome = 90 % MC/MDC), et (2) le filtrage par Budget Max (M€), Pied Fort et un mode « Moneyball » identifiant les pépites sous-cotées à fort Fit Tactique (ex. pour Arsenal 2024-25 au poste de Métronome : Dani Ceballos à 10 M€, Nikola Moro à 4 M€, Lamine Camara à 22 M€ et Marc Casadó à 30 M€ face à João Neves à 80 M€).

![Figure 15 — Validation externe indépendante (9 rôles GMM vs sous-postes Transfermarkt) et carte de scouting Moneyball (Fit % vs Valeur M€).](figures/fig15_transfermarkt_moneyball_validation.png)
*Figure 15 — Validation externe indépendante (9 rôles GMM vs sous-postes Transfermarkt) et carte de scouting Moneyball (Fit % vs Valeur M€).*

## Chapitre 8 — Architecture Modulaire & Application Web Spatial 3D

### 8.1 Ingénierie logicielle reproductible (sans Streamlit)

Contrairement aux prototypes monolithiques sous Streamlit, l'ensemble du projet suit une architecture modulaire prête pour la production : un package analytique (src/), un registre de modèles sérialisés (models/*.joblib), un serveur d'API REST asynchrone FastAPI (app/api.py, 9 endpoints testés avec zéro warning scikit-learn) et une interface client Spatial 3D découplée (Three.js WebGL + Plotly WebGL) disposant de quatre thèmes dynamiques (Broadcast Champions League Night par défaut, Pitchside Pro, mode Clair académique pour les captures, et Obsidian Gold).

| Endpoint FastAPI | Rôle fonctionnel & Modèles servis |
| --- | --- |
| GET /api/overview | KPI réels, métadonnées des 9 rôles GMM, 5 styles K-Means et presets du simulateur. |
| GET /api/players | Filtrage multi-critères (ligue, saison, rôle, hybrides, recherche) pour la Galaxie PCA 3D. |
| GET /api/players/{idx} | Fiche tactique complète : 9 probabilités GMM, entropie, radar 8 axes et 5 sosies PCA. |
| POST /api/predict/player-role | Simulateur Temps Réel : exécute Pipeline → PCA(7D) → GMM(K=9) en direct (<15 ms). |
| GET /api/compare | Comparateur Radar face-à-face entre deux joueurs-saisons réels avec deltas Per 90. |
| GET /api/teams & /trajectory/{club} | Cube Tactique 3D des 780 équipes-saisons et trajectoires temporelles 2017–2025. |
| GET /api/recommend/players-for-team | Moteur Scouting & Tactical Fit (score 0–100 %, points forts/vigilance, radar prototype). |
| GET /api/metrics | Métriques scientifiques consolidées (Scree/Horn, grille BIC, 5-fold CV, Lift Micro↔Macro). |

## Chapitre 9 — Discussion, Limites Scientifiques & Perspectives

### 9.1 Limites méthodologiques identifiées

- **Granularité agrégée par saison : **Les données FBref agrégées ne contiennent ni les coordonnées spatiales (x, y) de chaque action, ni le pied fort, empêchant de séparer la latéralité (Gauche vs Droite) ou de calculer des métriques sans ballon de type PPDA (Passes Allowed Per Defensive Action).
- **Absence des gardiens de but : **L'absence de variables dédiées aux gardiens (Save%, PSxG-GA, sorties aériennes) dans l'export source impose leur exclusion ; leur modélisation nécessiterait un pipeline séparé dédié.
- **Facteurs extra-tactiques non intégrés : **Le moteur Tactical Fit évalue l'adéquation purement tactique et statistique ; un recrutement réel requiert l'ajout de contraintes économiques (valeur marchande, salaire), physiques (vitesse de pointe, historique de blessures) et d'adaptation culturelle.

### 9.2 Perspectives d'évolution

- **Intégration de données événementielles & tracking : **Coupler notre pipeline à des données StatsBomb Open Data (VAEP, Pitch Control) pour enrichir la dimension spatiale et mesurer les appels sans ballon.
- **Modélisation dynamique de carrière : **Exploiter des chaînes de Markov ou des réseaux temporels sur les 8 saisons pour prédire la reconversion tactique d'un joueur avec l'âge (ex. passage d'Ailier Percutant à Meneur / Créateur).
- **Optimisation sous contraintes budgétaires : **Coupler le score Tactical Fit avec les valorisations Transfermarkt afin d'identifier les joueurs sous-cotés à fort retour sur investissement tactique (« Moneyball 3D »).

## Chapitre 10 — Conclusion Générale & Références

Ce projet démontre qu'une démarche rigoureuse de Data Science — commençant par un audit critique des données brutes avant toute modélisation — permet de transformer des statistiques footballistiques hétérogènes en un système d'aide à la décision tactique cohérent, interprétable et validé statistiquement. En combinant réduction de dimension certifiée (PCA 7D par Kaiser & Horn), clustering probabiliste anisotrope (GMM K* = 9 révélant 22,75 % de profils hybrides), validation croisée supervisée sans fuite (91,48 % global / 97,71 % sur profils purs), segmentation macro-tactique (K-Means K* = 5 sur 780 équipes-saisons) et recommandation conditionnelle par noyau (Tactical Fit), le système TactiScope 3D dépasse largement le cadre d'une analyse exploratoire classique pour offrir un véritable outil interactif de scouting et d'analyse tactique moderne.

### Bibliographie & Références Scientifiques

- [1] Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. Philosophical Magazine, 2(11), 559–572.
- [2] Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. Psychometrika, 30(2), 179–185.
- [3] Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. Journal of the Royal Statistical Society: Series B, 39(1), 1–22.
- [4] Schwarz, G. (1978). Estimating the dimension of a model. The Annals of Statistics, 6(2), 461–464.
- [5] Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20, 53–65.
- [6] Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.
- [7] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.
- [8] Fernández, J., & Bornn, L. (2018). Wide Open Spaces: A statistical technique for measuring space creation in professional soccer. MIT Sloan Sports Analytics Conference.
- [9] Decroos, T., Bransen, L., Van Haaren, J., & Davis, J. (2019). Actions Speak Louder than Goals: Valuing Player Actions in Soccer. ACM SIGKDD, 1851–1861.
- [10] FBref / StatsBomb (2017–2025). Big 5 European Leagues Player & Squad Advanced Statistics.

### Annexe — Reproductibilité complète du pipeline (random_state = 42)

L'intégralité des modèles, métriques JSON et 13 figures 300 DPI se régénère de manière déterministe en exécutant successivement les modules Python dans l'environnement virtuel .venv : src.data_preparation → src.pca_analysis → src.player_clustering → src.validation → src.team_styles → src.tactical_fit → src.generate_report → src.build_final_report, puis le serveur FastAPI via uvicorn app.api:app --host 127.0.0.1 --port 8000.
