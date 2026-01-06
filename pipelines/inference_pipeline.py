import joblib
import numpy as np

def predict_macros(height, weight, calories):
    model = joblib.load("models/macro_predictor/random_forest.pkl")
    scaler_X = joblib.load("models/macro_predictor/scaler_X.pkl")
    scaler_y = joblib.load("models/macro_predictor/scaler_y.pkl")

    X = scaler_X.transform([[height, weight, calories]])
    y_scaled = model.predict(X)
    y = scaler_y.inverse_transform(y_scaled)

    return dict(zip(
        ["protein", "carbs", "fat", "sugar"],
        np.round(y[0], 2)
    ))

