import streamlit as st
import numpy as np
import joblib

# Load model
model, scaler = joblib.load("model/wine_cultivar_model.pkl")

st.title("🍷 Wine Cultivar Prediction System")

st.write("Enter the chemical properties of the wine:")

# Input fields
alcohol = st.number_input("Alcohol", min_value=0.0)
malic_acid = st.number_input("Malic Acid", min_value=0.0)
ash = st.number_input("Ash", min_value=0.0)
alcalinity = st.number_input("Alcalinity of Ash", min_value=0.0)
flavanoids = st.number_input("Flavanoids", min_value=0.0)
color_intensity = st.number_input("Color Intensity", min_value=0.0)

if st.button("Predict Cultivar"):
    input_data = np.array([
        alcohol,
        malic_acid,
        ash,
        alcalinity,
        flavanoids,
        color_intensity
    ]).reshape(1, -1)

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    st.success(f"Predicted Wine Cultivar: **Cultivar {prediction + 1}**")
