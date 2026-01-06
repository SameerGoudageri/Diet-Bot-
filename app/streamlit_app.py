import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

import streamlit as st
from pipelines.inference_pipeline import predict_macros
from pipelines.recommendation_pipeline import recommend_foods

st.title("Diet Genie – AI Nutrition System")

height = st.number_input("Height (cm)")
weight = st.number_input("Weight (kg)")
calories = st.number_input("Daily Calories")

if st.button("Generate Diet"):
    macros = predict_macros(height, weight, calories)
    st.subheader("Predicted Daily Macros")
    st.json(macros)

    foods = recommend_foods(
        macros["protein"],
        macros["fat"],
        macros["carbs"]
    )

    st.subheader("Recommended Foods")
    st.dataframe(foods)
