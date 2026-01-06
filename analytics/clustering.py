import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def cluster_foods():
    df = pd.read_csv("data/processed/food_cleaned.csv")
    X = df[["Protein(g)", "Total lipid (fat)(g)", "Carbohydrate, by difference(g)"]]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=4, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(X_scaled)

    sns.scatterplot(x=reduced[:, 0], y=reduced[:, 1], hue=clusters)
    plt.title("Food Clustering Based on Nutritional Profiles")
    plt.show()
