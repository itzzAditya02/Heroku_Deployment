import streamlit as st
import pickle
import pandas as pd

# Load model
with open("modelfit.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🩺 Breast Cancer Prediction App")
st.write("This app predicts whether a tumor is **Malignant (1)** or **Benign (0)** using a trained ML model.")

# Define input fields for features
# NOTE: Replace with the actual column names from your dataset
feature_names = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
    "compactness_mean", "concavity_mean", "concave points_mean", "symmetry_mean", "fractal_dimension_mean"
]

user_input = {}
for feature in feature_names:
    user_input[feature] = st.number_input(f"Enter {feature}:", value=0.0)

# Convert input to dataframe
input_df = pd.DataFrame([user_input])

if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    result = "Malignant (1)" if prediction == 1 else "Benign (0)"
    st.success(f"Prediction: {result}")

