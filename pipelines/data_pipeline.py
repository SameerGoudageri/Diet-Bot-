import pandas as pd

def load_macro_data(path):
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()

    df["Food Energy (Calories/day)"] = (
        df["Food Energy (Calories/day)"]
        .astype(str)
        .str.replace(",", "")
        .astype(float)
    )

    return df.dropna()
