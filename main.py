import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

# 1. CHARGEMENT ET FILTRAGE INITIAL
# ---------------------------------
print("Chargement des données...")
df = pd.read_csv('Top5_League_Players_2017to2024_dataset.csv', sep=';', on_bad_lines='skip')

# Filtrer le temps de jeu et exclure les gardiens
df_filtered = df[(df['Playing Time_Min'] >= 900) & (df['pos_'] != 'GK')].copy()

# Fonction corrigée pour ne pas effacer le texte (les noms des joueurs)
def clean_numeric(x):
    if isinstance(x, str):
        try:
            return float(x.replace(',', '.'))
        except ValueError: # Si ce n'est pas un nombre, on retourne le texte tel quel
            return x
    return x

# Convertir toutes les colonnes possibles en numérique
for col in df_filtered.columns:
    df_filtered[col] = df_filtered[col].apply(clean_numeric)

# 2. SÉLECTION AUTOMATISÉE ET CONVERSION "PER 90"
# -----------------------------------------------
print("Préparation des 178 colonnes...")
# Isoler la variable de temps de jeu pour nos divisions
temps_de_jeu_90s = df_filtered['Playing Time_90s']

# Définir les colonnes à exclure de l'analyse (métadonnées et temps de jeu)
meta_cols = ['league', 'season', 'team', 'player', 'nation_', 'pos_', 'age_', 'born_']
time_cols = [col for col in df_filtered.columns if 'Playing Time' in col or '90s' in col]
cols_to_exclude = meta_cols + time_cols

# Identifier les colonnes purement statistiques (numériques)
stat_cols = [col for col in df_filtered.columns if col not in cols_to_exclude and df_filtered[col].dtype in ['float64', 'int64']]

# Traitement massif : diviser par 90s pour obtenir des ratios par match
# (On évite de diviser les colonnes qui sont déjà des pourcentages ou des ratios)
for col in stat_cols:
    if '%' not in col and '/90' not in col and 'Per 90' not in col:
        df_filtered[col] = df_filtered[col] / temps_de_jeu_90s

# Remplacer les valeurs manquantes (NaN) générées par les divisions ou les données absentes par 0
X = df_filtered[stat_cols].fillna(0)

# 3. NORMALISATION ET CONSERVATION DE 95% DE L'INFORMATION
# --------------------------------------------------------
print(f"Normalisation de {X.shape[1]} variables...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Au lieu de fixer 2 dimensions, on demande à la PCA de garder 95% de la variance
pca = PCA(n_components=0.95, random_state=42)
X_pca = pca.fit_transform(X_scaled)

print(f"La PCA a compressé les {X.shape[1]} colonnes en {X_pca.shape[1]} composantes principales.")
print("Nous avons conservé 95% de l'information du dataset d'origine sans aucun gaspillage !")

# 4. CLUSTERING GMM SUR LES COMPOSANTES PRINCIPALES
# -------------------------------------------------
print("Entraînement du GMM...")
n_clusters = 20 # Ex: Défenseur central, Latéral, Sentinelle, Relayeur, Créateur, Buteur
gmm = GaussianMixture(n_components=n_clusters, covariance_type='full', random_state=42)
df_filtered['Cluster'] = gmm.fit_predict(X_pca)

print(f"Score de Silhouette : {silhouette_score(X_pca, df_filtered['Cluster']):.3f}")

# 5. EXPORT ET ANALYSE
# --------------------
# On peut maintenant afficher le profil statistique des clusters sur TOUTES les variables
cluster_profiles = df_filtered.groupby('Cluster')[stat_cols].mean()

# Astuce : Afficher les 5 caractéristiques les plus fortes pour le Cluster 0
print("\nTop 5 des statistiques distinctives pour le Cluster 0 :")
cluster_0_profile = cluster_profiles.loc[0].sort_values(ascending=False)
print(cluster_0_profile.head(5))

# 1. Afficher les noms des joueurs connus dans le Cluster 0
print("\nExemple de joueurs dans le Cluster 0 :")
joueurs_c0 = df_filtered[df_filtered['Cluster'] == 0][['player', 'pos_', 'team']].head(10)
print(joueurs_c0)

# 2. Visualisation 2D du PCA avec les Clusters
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(12, 8))
# On utilise les 2 premières composantes de la PCA pour l'axe X et Y
sns.scatterplot(
    x=X_pca[:, 0],
    y=X_pca[:, 1],
    hue=df_filtered['Cluster'],
    palette='Set1',
    alpha=0.6,
    s=50
)

plt.title("Visualisation 2D des Rôles Tactiques (GMM sur 54 dimensions PCA)")
plt.xlabel("Axe PCA 1 (Ex: Volume de jeu / Création)")
plt.ylabel("Axe PCA 2 (Ex: Finition / Percussion)")
plt.legend(title="Clusters (Rôles)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()