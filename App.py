import streamlit as st
import pandas as pd
import joblib

# Load Models
linear = joblib.load("linear.pkl")
logistic = joblib.load("logistic.pkl")
knn = joblib.load("knn.pkl")
naive = joblib.load("naive_bayes.pkl")

# Load Encoders
brand_encoder = joblib.load("brand_encoder.pkl")
processor_encoder = joblib.load("processor_encoder.pkl")

st.set_page_config(page_title="Laptop Price Predictor", layout="centered")

st.title("💻 Laptop Price Predictor")

st.write("Predict Laptop Price or Purchase Status")

# Select Model
model = st.selectbox(
    "Select Model",
    (
        "Linear Regression",
        "Logistic Regression",
        "KNN",
        "Naive Bayes"
    )
)

st.subheader("Enter Laptop Details")

brand = st.selectbox(
    "Brand",
    list(brand_encoder.classes_)
)

processor = st.selectbox(
    "Processor",
    list(processor_encoder.classes_)
)

ram = st.selectbox("RAM (GB)", [4, 8, 16, 32])

storage = st.selectbox("Storage (GB)", [256, 512, 1024])

screen = st.number_input(
    "Screen Size",
    min_value=13.0,
    max_value=17.0,
    value=15.6
)

weight = st.number_input(
    "Weight (kg)",
    min_value=1.0,
    max_value=3.0,
    value=1.5
)

battery = st.number_input(
    "Battery Life (Hours)",
    min_value=2,
    max_value=15,
    value=6
)

warranty = st.selectbox(
    "Warranty (Years)",
    [1, 2, 3]
)

# Encode
brand = brand_encoder.transform([brand])[0]
processor = processor_encoder.transform([processor])[0]

# Input Data
input_data = pd.DataFrame({
    "Brand":[brand],
    "Processor":[processor],
    "RAM":[ram],
    "Storage":[storage],
    "ScreenSize":[screen],
    "Weight":[weight],
    "BatteryLife":[battery],
    "Warranty":[warranty]
})

if st.button("Predict"):

    if model == "Linear Regression":

        prediction = linear.predict(input_data)

        st.success(f"Predicted Laptop Price: ₹{prediction[0]:,.2f}")

    elif model == "Logistic Regression":

        prediction = logistic.predict(input_data)

        if prediction[0] == 1:
            st.success("Prediction: Purchased")
        else:
            st.error("Prediction: Not Purchased")

    elif model == "KNN":

        prediction = knn.predict(input_data)

        if prediction[0] == 1:
            st.success("Prediction: Purchased")
        else:
            st.error("Prediction: Not Purchased")

    elif model == "Naive Bayes":

        prediction = naive.predict(input_data)

        if prediction[0] == 1:
            st.success("Prediction: Purchased")
        else:
            st.error("Prediction: Not Purchased")