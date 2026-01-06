import joblib
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# =========================
# TRAINING FUNCTION
# =========================
def train_recommender(food_features):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(food_features)

    model = NearestNeighbors(n_neighbors=5, metric="euclidean")
    model.fit(scaled)

    joblib.dump(model, "models/food_recommender/nn_model.pkl")
    joblib.dump(scaler, "models/food_recommender/food_scaler.pkl")


# =========================
# INFERENCE FUNCTION
# =========================
def recommend_foods(protein, fat, carbs, top_k=5):
    model = joblib.load("models/food_recommender/nn_model.pkl")
    scaler = joblib.load("models/food_recommender/food_scaler.pkl")

    food_df = pd.read_csv("data/processed/food_cleaned.csv")

    X = food_df[
        ["Protein(g)", "Total lipid (fat)(g)", "Carbohydrate, by difference(g)"]
    ]

    input_scaled = scaler.transform([[protein, fat, carbs]])

    _, indices = model.kneighbors(input_scaled, n_neighbors=top_k)

    return food_df.iloc[indices[0]]
