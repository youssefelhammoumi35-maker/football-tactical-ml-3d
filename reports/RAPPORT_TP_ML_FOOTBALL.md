# Rapport de TP — Analyse Tactique en Football par Machine Learning

**Module :** Apprentissage Automatique (Machine Learning) — Master SDSI (S1)  
**Établissement :** Faculté des Sciences et Techniques de Fès (FST Fès) — Université Sidi Mohamed Ben Abdellah  
**Réalisé par :** Youssef EL HAMMOUMI  
**Encadré par :** Pr. Jamal EL KHAROUBI  
**Année universitaire :** 2025 – 2026

---

## 1. Objectif du TP

Ce travail pratique a pour but d'appliquer différentes méthodes de Machine Learning (réduction de dimension, clustering non supervisé, classification supervisée et recommandation) sur des données réelles de football issues des **5 grands championnats européens** (*Premier League, La Liga, Serie A, Bundesliga, Ligue 1*).

Le projet s'articule autour de **3 axes complémentaires**, avec une comparaison systématique de plusieurs algorithmes sur chaque axe afin de justifier objectivement la méthode retenue :

1. **Axe 1 — Profilage des joueurs (Micro-analyse) :** déterminer le rôle tactique réel d'un joueur (et détecter les profils hybrides) à partir de ses statistiques *Per 90*.
2. **Axe 2 — Classification des styles d'équipes (Macro-analyse) :** identifier automatiquement la philosophie de jeu collective de chaque équipe.
3. **Axe 3 — Recommandation *Tactical Fit* (Joueur ↔ Équipe) :** identifier les joueurs dont les statistiques correspondent le mieux au style de jeu d'une équipe cible (avec option *Moneyball* via les valeurs marchandes Transfermarkt).

---

## 2. Présentation simple du Dataset

### 2.1 Sources de données utilisées

| Source | Rôle dans le TP | Volume brut | Couverture |
| :--- | :--- | ---: | :--- |
| **FBref / StatsBomb (historique)** | Entraînement et validation des modèles | `22 929` lignes × `178` colonnes | 8 saisons complètes (`2017-18` → `2024-25`) |
| **FBref / Opta via Kaggle (v25)** | Extension hors-échantillon (*out-of-time*) | `2 433` lignes × `267` colonnes | Saison `2025-26` (21 journées, 96 clubs) |
| **Transfermarkt (Open Data)** | Enrichissement valeur marchande (€M), pied fort, taille | `50 149` joueurs, `656 301` valorisations | Matching de **`97,54 %`** sur les 9 saisons |

> **Remarque sur le format brut :** le fichier historique `Top5_League_Players_2017to2024_dataset.csv` est encodé en `utf-8-sig`, avec le point-virgule (`;`) comme séparateur de colonnes et la virgule (`,`) comme séparateur décimal (ex. `71,1`).

### 2.2 Jeu de données final après filtrage

- **Base d'entraînement (8 saisons complètes, 2017–2025) :** **`11 889` joueurs-saisons** et **`780` équipes-saisons**.
- **Base complète déployée (9 saisons, 2017–2026) :** **`13 114` joueurs-saisons** (`+1 225` en 2025-26) et **`876` équipes-saisons** (`+96` en 2025-26).
- **Pourquoi figer l'entraînement sur 2017–2025 ?** La saison `2025-26` étant en cours (21 journées), elle est projetée en **inférence hors-échantillon** dans les modèles déjà entraînés afin d'éviter toute dérive des clusters tout en validant la capacité de généralisation temporelle.

---

## 3. Préparation des données (Data Preparation)

Un audit approfondi des `178` colonnes brutes a montré que les données ne pouvaient pas être injectées directement dans les algorithmes. Les étapes suivantes ont été mises en place dans un pipeline reproductible (`random_state=42`) :

### 3.1 Filtrage de qualité
- **Doublons :** `0` doublon détecté sur les données brutes.
- **Exclusion des gardiens (`GK`) :** `959` lignes retirées, car les statistiques d'un gardien ne sont pas comparables à celles d'un joueur de champ.
- **Filtre de temps de jeu minimal :** conservation des joueurs ayant joué au moins **`900` minutes** (10 matchs complets) sur les saisons complètes — et **`600` minutes** (seuil proportionnel) sur la saison `2025-26` — afin d'éviter les ratios *Per 90* explosifs sur quelques minutes jouées.

### 3.2 Corrections d'anomalies & sélection de 36 variables tactiques
1. **Correction des tacles par tiers (`Tkl_Def/Mid/Att 3rd`) :** dans les données initiales, ces variables étaient restées en totaux bruts au lieu d'être ramenées *Per 90*, ce qui pénalisait artificiellement la Ligue 1 2019-20 (saison arrêtée pour COVID). Leur conversion en *Per 90* a corrigé ce biais (indice de pressing moyen de Ligue 1 19-20 passé de `-0,702` à `-0,092`).
2. **Correction des pourcentages :** vérification qu'aucun taux (`Cmp%`, `SoT%`, `Tkl%`, `Won%`) n'était divisé par les 90 minutes.
3. **Suppression des redondances et fuites :** élimination des variables purement administratives, des indicateurs dépendant du résultat collectif (`+/-`, points) et des paires fortement colinéaires ($|r| \ge 0{,}95$).
4. **Sélection finale de `36` variables tactiques *Per 90*** équilibrées sur 5 piliers métier :
   - **Création & Finition (7) :** `npxG`, `xAG`, `Sh/90`, `SoT%`, `SCA`, `PPA`, `CrsPA`.
   - **Progression & Percussion (7) :** `PrgC`, `PrgP`, `PrgR`, `Carries_1/3`, `Carries_CPA`, `Take-Ons_Att`, `Take-Ons_Succ%`.
   - **Passes & Distribution (8) :** `Total_Cmp`, `Total_Cmp%`, `Long_Att`, `Long_Cmp%`, `1/3`, `Crs`, `Sw`, `TB`.
   - **Occupation Spatiale (4) :** `Touches_Def 3rd`, `Touches_Mid 3rd`, `Touches_Att 3rd`, `Touches_Att Pen`.
   - **Activité Défensive & Duels (10) :** `Tkl_Def 3rd`, `Tkl_Mid 3rd`, `Tkl_Att 3rd`, `Tkl%`, `Int`, `Blocks`, `Clr`, `Recov`, `Aerial_Won`, `Aerial_Won%`.

### 3.3 Prétraitement statistique (sans *data leakage*)
- **Imputation médiane** sur les rares valeurs manquantes (`< 0,9 %`, ex. `Take-Ons_Succ%` pour les joueurs ne tentant aucun dribble).
- **Winsorisation aux quantiles `0,5 % – 99,5 %`** (`3 281` cellules bornées) pour limiter l'influence des valeurs extrêmes sans supprimer de joueurs.
- **Standardisation Z-score** ($\mu = 0, \sigma = 1$) indispensable pour la PCA, le clustering basé sur les distances et les modèles linéaires.

---

## 4. Axe 1 — Profilage des joueurs (Statistiques → Rôle tactique)

### 4.1 Réduction de dimension par PCA
Avant le clustering, une **Analyse en Composantes Principales (PCA)** est appliquée aux 36 variables standardisées :
- **Critère de Kaiser ($\lambda > 1$) :** `7` composantes retenues.
- **Analyse Parallèle de Horn (95e percentile, 100 simulations) :** `7` composantes retenues.
- **Variance expliquée cumulée :** **`77,42 %`** sur les 7 axes (`61,73 %` sur les 3 premiers axes : PC1 = Axe Offensif vs Défensif, PC2 = Volume de Construction/Contrôle, PC3 = Jeu Direct & Aérien vs Jeu Combiné).

> **Justification du choix (PCA à 7 dimensions) :** travailler directement en 36 dimensions dilue les distances euclidiennes (*fléau de la dimensionnalité*) et laisse subsister du bruit. La convergence exacte entre Kaiser et Horn valide mathématiquement le choix $d^* = 7$.

### 4.2 Comparaison des algorithmes de clustering non supervisé (à $K = 9$)

Une grille complète de `27` modèles GMM (`full`, `diag`, `tied` pour $K \in [4, 12]$) a été comparée à **K-Means** et à la **Classification Ascendante Hiérarchique (CAH Ward)** :

| Algorithme ($K = 9$) | BIC (plus bas = mieux) | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | Probabilités & Hybrides |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **GMM (`full`) — Retenu** | **`284 945,7`** | `0,1757` | `1,7164` | `2 750,5` | **Oui (`22,75 %` hybrides)** |
| GMM (`diag`) | `294 780,2` | `0,1816` | `1,5751` | `2 908,8` | Oui (`23,13 %`) |
| GMM (`tied`) | `296 109,6` | `0,1771` | `1,6328` | `2 731,0` | Oui (`18,18 %`) |
| K-Means | N/A | **`0,2006`** | **`1,4934`** | **`3 221,8`** | Non (affectation rigide) |
| CAH (Ward) | N/A | `0,1546` | `1,6891` | `2 719,6` | Non (affectation rigide) |

*Accord inter-algorithmes :* `ARI(GMM, K-Means) = 0,6256`, `ARI(GMM, CAH) = 0,5722`.

> **Justification du choix (`GMM covariance='full', K=9`) :**
> 1. **Supériorité statistique :** le GMM `full` écrase `diag` et `tied` au critère **BIC** (`-9 834` points), ce qui prouve que les rôles de football ont des formes **elliptiques corrélées** et non sphériques.
> 2. **Besoin métier (profils hybrides) :** même si K-Means obtient un score de Silhouette géométrique légèrement supérieur (`0,2006` vs `0,1757`, car la Silhouette favorise par définition les boules sphériques), K-Means force chaque joueur dans une seule case. Le GMM fournit un **vecteur de probabilités**, permettant d'identifier les joueurs polyvalents/hybrides (`p_max < 0,80`, soit `2 705` joueurs sur train et `3 050` sur 9 saisons, ex. Achraf Hakimi ou Federico Valverde).
> 3. **Choix de $K = 9$ :** offre la granularité tactique idéale entre défenseurs centraux (Stoppeur / Relanceur), latéraux/pistons, milieux (Sentinelle / Métronome / Meneur) et attaquants (Ailier Liaison / Ailier Percutant / Buteur-Pivot).

### 4.3 Validation supervisée des 9 rôles (5-fold Stratified Cross-Validation)

Pour vérifier que les 9 rôles découverts sont cohérents et prédictibles à partir des 36 statistiques brutes *Per 90*, **4 classifieurs supervisés** ont été évalués en validation croisée stratifiée 5-fold (sans fuite de données) :

| Modèle supervisé | Accuracy (5-fold) | F1-Macro | Kappa Cohen | Log-Loss (↓) | Acc. Joueurs Purs | Acc. Hybrides | Temps (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HistGradientBoosting — Retenu** | **`91,48 % ± 0,37`** | **`90,32 %`** | **`0,9023`** | `0,3309` | **`97,71 %`** | **`70,31 %`** | `22,4` |
| Logistic Regression | `90,02 % ± 0,56` | `88,42 %` | `0,8856` | **`0,2619`** | `96,81 %` | `66,95 %` | **`2,8`** |
| Extra Trees | `89,35 % ± 0,50` | `87,50 %` | `0,8777` | `0,4022` | `96,06 %` | `66,58 %` | `11,5` |
| Random Forest | `88,59 % ± 0,50` | `86,96 %` | `0,8692` | `0,3769` | `95,59 %` | `64,84 %` | `40,7` |

> **Justification du choix (`HistGradientBoosting`) :**
> - Il obtient la meilleure **Accuracy (`91,48 %`)**, le meilleur **F1-Macro (`90,32 %`)** et la meilleure séparation sur les joueurs purs (**`97,71 %`**), tout en étant près de 2× plus rapide que Random Forest.
> - L'écart net entre joueurs purs (`97,71 %`) et profils hybrides (`70,31 %`) est une preuve forte de cohérence : les rares désaccords du classifieur se situent exactement sur les joueurs frontaliers que le GMM avait lui-même marqués comme hybrides.

---

## 5. Axe 2 — Classification des styles d'équipes (Macro-analyse)

### 5.1 Construction des 3 indices tactiques collectifs
Les performances individuelles sont agrégées par `(Équipe, Saison)` avec une **moyenne pondérée par les minutes jouées**, puis résumées en 3 indices standardisés (Z-score) :
1. **Indice de Possession :** volume et précision de passes (`Total_Cmp`, `Total_Cmp%`), touches en zone médiane/offensive.
2. **Indice de Verticalité (Jeu direct) :** ratio de passes longues (`Long_Att`), dégagements (`Clr`), duels aériens vs jeu court combiné.
3. **Indice de Pressing Haut :** tacles dans le tiers offensif (`Tkl_Att 3rd_p90`), récupérations hautes et touches offensives.

### 5.2 Comparaison de 5 algorithmes de clustering d'équipes (à $K = 5$)

| Algorithme ($K = 5$) | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | Stabilité Bootstrap (ARI ↑) | Score Composite (/100) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **K-Means — Retenu** | `0,2599` | **`1,1013`** | **`384,0`** | **`0,9115`** | **`99,3`** |
| Spectral Clustering | **`0,2613`** | `1,1101` | `375,6` | `0,8507` | `95,3` |
| GMM (`full`) | `0,2280` | `1,2088` | `319,1` | `0,6406` | `49,5` |
| CAH (Ward) | `0,2107` | `1,3167` | `309,6` | `0,4429` | `19,1` |
| BIRCH | `0,2020` | `1,2571` | `262,9` | `0,2618` | `6,9` |

> **Justification du choix (`K-Means, K=5`) :**
> - Contrairement à l'Axe 1 (espace 7D/36D avec rôles hybrides), nous sommes ici dans un espace **3D compact et centré-réduit** (`780` équipes-saisons en train, `876` au total).
> - **K-Means** domine largement au score composite (**`99,3/100`**), obtient les meilleurs **Davies-Bouldin (`1,1013`)** et **Calinski-Harabasz (`384,0`)**, et surtout une **stabilité bootstrap exceptionnelle (`ARI = 0,9115`)** contre `0,64` pour GMM et `0,44` pour CAH.
> - Les 5 philosophies obtenues sont immédiatement lisibles : *Domination Totale (Possession & Pressing Haut)*, *Contrôle Patient & Bloc Médian*, *Gegenpressing & Transitions Directes*, *Bloc Bas Compact & Attentiste*, et *Jeu Direct & Transitions Longues*.

---

## 6. Axe 3 — Recommandation *Tactical Fit* (Joueur ↔ Équipe)

### 6.1 Protocole d'évaluation sans fuite de données
L'objectif est de recommander, pour un club donné et un rôle recherché, les joueurs les plus compatibles avec le **style de jeu** du club.  
Pour comparer équitablement **7 algorithmes de Machine Learning** (non supervisés géométriques vs supervisés), nous avons mis en place une validation croisée **5-fold `GroupKFold` groupée par club (`Squad`)** : aucun joueur d'un club testé n'apparaît dans l'entraînement.

### 6.2 Comparaison des 7 algorithmes testés

| Algorithme | Famille | ROC-AUC (↑) | Precision@10 (↑) | NDCG@10 (↑) | Séparation (Gap σ ↑) | Temps (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (Style-Affinity) — Retenu** | Supervisé Linéaire | **`0,8200`** | **`70,00 %`** | **`0,7079`** | **`+1,266 σ`** | `4,02` |
| HistGradientBoosting (Style-Affinity) | Supervisé Boosting | `0,7977` | `63,33 %` | `0,6371` | `+1,128 σ` | `30,99` |
| Hybride (Kernel + HGB) | Ensemble Hybride | `0,7932` | `61,78 %` | `0,6300` | `+1,123 σ` | `31,02` |
| Random Forest (Style-Affinity) | Supervisé Forêts | `0,7849` | `57,78 %` | `0,5921` | `+1,088 σ` | `61,76` |
| TacticalFit Kernel 36D (pondéré FI) | Non-paramétrique | `0,6528` | `40,67 %` | `0,4341` | `+0,491 σ` | `0,03` |
| k-NN Cosinus (36D) | Géométrique | `0,6308` | `40,89 %` | `0,4052` | `+0,422 σ` | **`0,02`** |
| Distance de Mahalanobis (36D) | Ellipsoïdale | `0,5678` | `34,44 %` | `0,3552` | `+0,231 σ` | `0,35` |

> **Justification du choix (`LogisticRegression Style-Affinity` couplée au rôle GMM) :**
> 1. **Pourquoi les modèles supervisés battent-ils nettement les distances (`+19 points` d'AUC vs k-NN Cosinus) ?** Une distance géométrique brute (k-NN ou Mahalanobis) donne le même poids à toutes les variables, alors que seules certaines statistiques (volume de passes, pressing haut, progression) signent réellement l'appartenance à un style collectif.
> 2. **Pourquoi Logistic Regression bat-elle HistGradientBoosting (`0,8200` vs `0,7977`) ?** Sur 36 variables continues déjà standardisées et winsorisées, une régression logistique régularisée L2 généralise mieux à de nouveaux clubs (*GroupKFold*) sans sur-apprentissage, tout en étant **7,7× plus rapide** et parfaitement interprétable.
> 3. **Score final en pratique & mode Moneyball :** le moteur de recommandation combine la probabilité de rôle GMM, l'affinité de style `LogisticRegression` et (en option) la valeur marchande **Transfermarkt (€M)** pour repérer les recrues au meilleur rapport qualité/prix.

---

## 7. Synthèse générale des choix & Déploiement

| Axe du TP | Algorithmes comparés | Méthode retenue | Métrique clé | Justification principale |
| :--- | :--- | :--- | :--- | :--- |
| **Prétraitement** | 178 cols brutes vs 36 cols Per-90 | **36 features + PCA 7D** | `77,42 %` variance (Kaiser = Horn = 7) | Supprime la colinéarité, le biais COVID et le fléau de la dimension |
| **Axe 1a — Rôles (Non supervisé)** | GMM (`full/diag/tied`), K-Means, CAH | **GMM (`full`, $K=9$)** | `BIC = 284 945,7` · `22,75 %` hybrides | Seul modèle probabiliste à covariance complète capturant les hybrides |
| **Axe 1b — Rôles (Supervisé)** | HistGB, LogReg, ExtraTrees, RF | **HistGradientBoosting** | `91,48 %` Acc (`97,71 %` joueurs purs) | Meilleure précision 5-fold CV et excellente cohérence aux frontières |
| **Axe 2 — Styles d'équipes** | K-Means, Spectral, GMM, CAH, BIRCH | **K-Means ($K=5$)** | Score `99,3/100` · `ARI = 0,9115` | Meilleure stabilité bootstrap et centroïdes 3D directement lisibles |
| **Axe 3 — Tactical Fit** | LogReg, HistGB, Hybride, RF, Kernel, k-NN, Mahalanobis | **Logistic Regression** (+ GMM & Transfermarkt) | `AUC = 0,8200` · `P@10 = 70,0 %` | Meilleure généralisation inter-clubs (*GroupKFold*), rapide et sans sur-apprentissage |

Enfin, tous les modèles entraînés (`.joblib`) ont été déployés dans une **application Web interactive 3D** (backend **FastAPI** + frontend **Three.js / Plotly**) permettant de tester en temps réel les 3 objectifs sur les **`13 114` joueurs** et **`876` équipes** (2017–2026).
