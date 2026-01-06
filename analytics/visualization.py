import matplotlib.pyplot as plt
import pandas as pd

def plot_macro_distribution():
    df = pd.read_csv("data/processed/macro_cleaned.csv")
    df[["Protein (grams/day)", "Carbs (grams/day)", "Fat (grams/day)"]].mean().plot(
        kind="bar", title="Average Daily Macronutrient Requirement"
    )
    plt.ylabel("Grams per Day")
    plt.show()
