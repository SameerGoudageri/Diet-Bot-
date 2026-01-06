from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import joblib

def train_macro_model(X, y, config):
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y)

    model = RandomForestRegressor(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        random_state=config["random_state"]
    )

    model.fit(X_scaled, y_scaled)

    joblib.dump(model, "models/macro_predictor/random_forest.pkl")
    joblib.dump(scaler_X, "models/macro_predictor/scaler_X.pkl")
    joblib.dump(scaler_y, "models/macro_predictor/scaler_y.pkl")
