# Plan de Soutenance — Master SDSI (S1)
## « Analyse Tactique en Football par Apprentissage Automatique (Top 5 Européen, 2017–2025) »

**Format recommandé** : **14 diapositives** · **15 minutes de présentation** (dont **2 min 30 de démo live 3D**) + **Questions du jury**.

---

## Structure diapositive par diapositive

| Slide | Titre | Durée | Figure / Visuel à insérer | Messages & Chiffres clés à dire à l'oral |
|---:|---|---:|---|---|
| **1** | **Page de titre** | 0:30 | Capture *Command Center 3D* (`UCL Night`) | Contexte Master SDSI, périmètre : **8 saisons (2017–2025)**, **Top 5 Européen**, **11 889 joueurs-saisons**, **780 équipes-saisons**. |
| **2** | **Problématique & Limites des postes traditionnels** | 1:00 | Schéma 3 axes (Micro / Macro / Recrutement) | Pourquoi `DF / MF / FW` ne suffit plus : Achraf Hakimi ou Alexander-Arnold sont étiquetés `DF` mais créent plus que des milieux offensifs. Objectif : passer d'étiquettes statiques à des **rôles probabilistes**, des **philosophies collectives** et un **moteur de recrutement (*Tactical Fit*)**. |
| **3** | **Audit des données & Ingénierie des features (Phase 1)** | 1:30 | Tableau comparatif *Avant (168)* vs *Après (36)* | **Point fort méthodologique !** Expliquer les 4 anomalies réelles corrigées : (1) bug `Tackles_* 3rd` en totaux bruts (biais COVID Ligue 1 19–20 : `-0,702 → -0,092`), (2) `29` ratios doublement divisés, (3) `23` paires $|r| \ge 0,99$ supprimées, (4) zéro *feature leakage* (exclusion temps de jeu & `Team Success`). Pipeline sérialisé : `Imputation médiane → Winsorisation 0,5%–99,5% → Z-score`. |
| **4** | **Réduction de dimension par PCA (Phase 2)** | 1:15 | `fig01_pca_scree_variance.png` | Convergence exacte **Kaiser ($\lambda > 1$) = Analyse Parallèle de Horn (95e pct) = `7` composantes** (`77,42 %` de variance ; compression de `80,6 %`), dont `61,73 %` sur `(PC1, PC2, PC3)`. |
| **5** | **Interprétation footballistique des axes PCA** | 1:00 | `fig02_pca_loadings_pc1_pc4.png` + `fig03_pca_projection_positions.png` | **PC1 (36,1 %)** : Hauteur terrain · **PC2 (17,6 %)** : Construction vs Finition · **PC3 (8,0 %)** : Couloirs/Centres vs Axe central · **PC4 (5,2 %)** : Pressing actif vs Jeu long. |
| **6** | **Sélection du modèle de clustering : GMM vs K-Means / CAH Ward** | 1:15 | `fig04_gmm_bic_benchmark.png` | Grille 27 GMM (`full`, `diag`, `tied` × $K=4..12$). `full` domine de **> 9 800 pts BIC**. Chute nette de **`-318,7` BIC** entre $K=8$ et **$K^*=9$** (séparation *Métronome* vs *Meneur / Créateur & Piston*). Accord robuste inter-algorithmes (`ARI = 0,6256`), mais seul GMM modélise des ellipsoïdes et fournit $P(c_k \mid x)$. |
| **7** | **Taxonomie des 9 rôles tactiques découverts** | 1:15 | `fig06_roles_radar_profiles.png` | Parcourir la progression défense $\to$ attaque (`DC Stoppeur`, `DC Relanceur`, `Latéral Défensif`, `Sentinelle`, `Métronome`, `Meneur/Créateur`, `Ailier/MO Liaison`, `Ailier Percutant`, `Buteur/Pivot`). Chaque radar a une signature unique. |
| **8** | **Apport majeur : Détection des profils hybrides** | 1:15 | `fig05_player_roles_pca_hybrid.png` + `fig13_hybrid_case_studies.png` | **`2 705` profils hybrides (`22,75 %`)** quantifiés par entropie de Shannon ($p_1 < 75\text{ \%}$, $p_2 \ge 20\text{ \%}$). Exemples frappants : **Rodri** (`64 % Meneur / 36 % Métronome`), **Griezmann** (`50 % / 42 %`), **Gvardiol** (`46 % / 33 %`), **Timber** (`38 % / 33 %`). |
| **9** | **Validation croisée supervisée (5-fold CV) & Feature Importance** | 1:15 | `fig07_cv_benchmark_confusion.png` + `fig08_feature_importance.png` | **`HistGradientBoosting` : `91,48 % ± 0,37 %`** (`Kappa = 0,9023`). **Argument massue** : **`97,71 %`** sur les joueurs purs vs `70,31 %` sur les hybrides, et `0,0 %` de confusion entre rôles opposés. Équilibre parfait des 5 piliers (`17 %–24 %` chacun). |
| **10** | **Macro-analyse : 5 philosophies d'équipes & Trajectoires 2017–2025** | 1:15 | `fig09_team_kmeans_selection.png` + `fig10_team_styles_trajectories.png` | `780` équipes-saisons, `K* = 5` (Coude + min local `Davies-Bouldin = 1,1013`). Corrélations validées (`Poss ↔ Vert = -0,571`). Trajectoires : transformation d'**Arsenal** (`Press +0,30 → +2,70`), **Leverkusen** (Xabi Alonso), **PSG 24-25** (`Pos +3,08, Press +2,81`). |
| **11** | **Pont Micro ↔ Macro & Moteur de Recrutement (*Tactical Fit*)** | 1:30 | `fig11_team_style_role_matrix.png` + `fig12_tactical_fit_showcase.png` | **Lift Micro↔Macro** : les équipes *Possession & Pressing* utilisent **2,67× plus** d'*Ailiers Percutants* et **2,15× plus** de *DC Relanceurs* (vs **0,38×** *DC Stoppeurs*). Formule explicable *Tactical Fit* (`50 % Style + 30 % Rôle + 20 % ADN`) : ex. **Marc Casadó (93,9 %)** pour Arsenal, **Balerdi (96,3 %) / Cubarsí (95,0 %)** pour le PSG, **Vermeeren (93,1 %)** pour l'Atlético. |
| **12** | **Architecture Web 3D & Démo Live (FastAPI + Three.js + Plotly)** | 2:30 | **DÉMO LIVE** sur `http://127.0.0.1:8000` | Script de démo en 4 clics (voir ci-dessous). Souligner l'architecture découplée (API REST `.joblib` + WebGL 3D, 0 warning, 4 thèmes dont mode Clair). |
| **13** | **Limites scientifiques & Perspectives** | 0:45 | Encadré structuré 4 points | (1) Absence de données événementielles $(x,y)$ (latéralité G/D, pressing sans ballon/PPDA), (2) Gardiens exclus faute de stats `PSxG/Save%` dans l'export, (3) Intégration future de données physiques (tracking, vitesse) et valeur marchande (Transfermarkt) pour optimiser le ROI recrutement. |
| **14** | **Conclusion & Questions** | 0:15 | QR code / résumé 4 KPI | Remerciements & ouverture aux questions du jury. |

---

## Script de la Démo Live (2 min 30 — Zéro temps mort)

1. **Command Center 3D (25 s)** : faire tourner la pelouse 3D Three.js, cliquer sur la sphère `Métronome / Regista` puis basculer 2 secondes sur le thème `Clair` et revenir à `UCL Night` pour montrer la finition UI.
2. **Galaxie PCA 3D (30 s)** : cocher *« Hybrides uniquement »*, passer en coloration *« Par Hybridité (Entropie) »*, cliquer un joueur hybride pour montrer sa distribution de probabilités GMM et ses 5 sosies.
3. **Simulateur Temps Réel GMM (35 s)** : cliquer le preset *« Hybride Box-to-Box (50/50) »* (`Sentinelle 63,6 % + Métronome 23,8 %`), puis monter le curseur `npxG / 90` et `Tirs / 90` en direct pour voir le profil basculer vers un profil offensif en temps réel via l'API FastAPI.
4. **Scouting & Tactical Fit (60 s)** : lancer **Paris S-G (2024-25)** + *DC Relanceur* + Âge max `25` $\to$ montrer `#1 Balerdi (96,3 %)`, `#2 Upamecano`, `#4 Pau Cubarsí (17 ans, 95,0 %)` et cliquer pour superposer le radar de la recrue au prototype idéal du club.

---

## 7 Questions probables du Jury (et réponses béton chiffrées)

1. **« Pourquoi avoir choisi `GMM` alors que `K-Means` a une meilleure Silhouette (`0,2006` vs `0,1757`) ? »**
   - *Réponse* : La Silhouette repose sur la distance euclidienne isotrope, qui est précisément la fonction objectif de K-Means — elle pénalise mécaniquement les formes ellipsoïdales. Sur le critère probabiliste **BIC**, `GMM full` surclasse les covariances diagonales/partagées de **> 9 800 points**, prouvant l'anisotropie des rôles. Surtout, seul GMM fournit des **probabilités a posteriori** permettant d'identifier les `2 705` profils hybrides et d'alimenter le moteur *Tactical Fit*.
2. **« Pourquoi `K = 9` et pas `K = 11` où le BIC est légèrement plus bas (`284 835,7` vs `284 945,7`) ? »**
   - *Réponse* : Par principe de **parcimonie** : `98,9 %` de la baisse totale du BIC entre $K=4$ et $K=11$ est déjà captée à $K=9$ (après une chute majeure de `-318,7` entre $K=8$ et $K=9$). Au-delà, le gain est marginal (`-87` puis `-23` avant remontée à $K=12$) au prix d'une perte de compacité (Silhouette `0,1757 → 0,1645`).
3. **« N'y a-t-il pas un raisonnement circulaire à valider des clusters GMM par un classifieur supervisé ? »**
   - *Réponse* : Excellente remarque ! Le but n'est pas de mesurer une vérité terrain externe (nous avons déjà vérifié l'alignement *a posteriori* sur `Pos` FBref et sur des joueurs réels), mais de tester la **séparabilité géométrique hors-échantillon** dans l'espace brut des **36 variables** (hors PCA) et de vérifier que les rares erreurs se concentrent sur les hybrides (`97,71 %` sur purs vs `70,31 %` sur hybrides, `0 %` entre rôles opposés).
4. **« Comment avez-vous évité le *data leakage* ? »**
   - *Réponse* : À trois niveaux : (1) exclusion en Phase 1 des variables de résultat collectif (`Team Success`) et temps de jeu ; (2) ajustement de `StandardScaler` **à l'intérieur de chaque fold** en 5-fold CV ; (3) calcul de la *Permutation Importance* sur le fold de validation uniquement.
5. **« Pourquoi avoir exclu les gardiens (`GK`) et filtré à `>= 900` minutes ? »**
   - *Réponse* : `900` minutes (10 matchs pleins) stabilise les ratios *Per 90* en évitant la variance extrême des joueurs entrés 20 minutes. Les `959` gardiens sont exclus car le dataset FBref standard ne contient aucune variable spécifique aux gardiens (`Save%`, `PSxG`) — les garder écraserait toute la variance de la PCA.
6. **« Comment fonctionne mathématiquement le score *Tactical Fit* ? »**
   - *Réponse* : Pour un club $c$ de coordonnées 3D $v_c$, on construit un **prototype 36D pondéré par noyau gaussien** sur les joueurs du rôle cible appartenant aux équipes stylistiquement les plus proches de $c$. Le score combine `50 %` de proximité cosinus/RBF pondérée par *Feature Importance* face à ce prototype, `30 %` de probabilité GMM $P(r \mid x)$ et `20 %` d'alignement ADN collectif.
7. **« Quelles sont les limites principales du jeu de données ? »**
   - *Réponse* : Données agrégées par saison (pas de coordonnées spatiales $(x,y)$ permettant de séparer pied gauche/droit ni de mesurer le pressing sans ballon type PPDA), et pas de données de blessures/salaires. L'architecture modulaire est toutefois prête à intégrer ces sources sans refonte.
