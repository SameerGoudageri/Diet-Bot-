from pipelines.data_pipeline import load_macro_data
from pipelines.training_pipeline import train_macro_model
import yaml


def retrain():
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Use path from config (more realistic & automated)
    macro_file = config["data"]["macro_file"]

    df = load_macro_data(macro_file)

    X = df[[
        "Height",
        "Weight",
        "Food Energy (Calories/day)"
    ]]

    y = df[[
        "Protein (grams/day)",
        "Carbs (grams/day)",
        "Fat (grams/day)",
        "Sugar (grams/day)"
    ]]

    # 🔥 THIS IS THE KEY FIX
    train_macro_model(X, y, config["model"]["random_forest"])


if __name__ == "__main__":
    retrain()
