
import streamlit as st
import pandas as pd
import joblib

# Load trained models
lr = joblib.load("logistic_regression.pkl")
rf = joblib.load("random_forest.pkl")
svm = joblib.load("svm.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️"
)

st.title("❤️ UCI Heart Disease Prediction")
st.write("Machine Learning Baseline Model")

# Model selection
model_name = st.sidebar.selectbox(
    "Select Model",
    ["Logistic Regression", "Random Forest", "SVM"]
)

st.subheader("Patient Information")

age = st.number_input("Age", 1, 100, 50)

sex = st.selectbox(
    "Sex",
    [0, 1],
    format_func=lambda x: "Female" if x == 0 else "Male"
)

cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])

trestbps = st.number_input(
    "Resting Blood Pressure",
    80, 220, 120
)

chol = st.number_input(
    "Cholesterol",
    100, 600, 200
)

fbs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dl",
    [0, 1]
)

restecg = st.selectbox(
    "Resting ECG",
    [0, 1, 2]
)

thalach = st.number_input(
    "Maximum Heart Rate",
    60, 220, 150
)

exang = st.selectbox(
    "Exercise Induced Angina",
    [0, 1]
)

oldpeak = st.number_input(
    "ST Depression",
    0.0, 10.0, 1.0
)

slope = st.selectbox(
    "Slope",
    [0, 1, 2]
)

ca = st.selectbox(
    "Number of Major Vessels",
    [0, 1, 2, 3]
)

thal = st.selectbox(
    "Thalassemia",
    [0, 1, 2, 3]
)

if st.button("Predict Heart Disease"):

    input_data = pd.DataFrame([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]], columns=[
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal"
    ])

    # Select model
    if model_name == "Logistic Regression":

        input_scaled = scaler.transform(input_data)

        prediction = lr.predict(input_scaled)[0]
        probability = lr.predict_proba(input_scaled)[0][1]

    elif model_name == "SVM":

        input_scaled = scaler.transform(input_data)

        prediction = svm.predict(input_scaled)[0]
        probability = svm.predict_proba(input_scaled)[0][1]

    else:

        prediction = rf.predict(input_data)[0]
        probability = rf.predict_proba(input_data)[0][1]

    st.subheader("Prediction")

    if prediction == 1:
        st.error("Heart Disease Detected")
    else:
        st.success("No Heart Disease Detected")

    st.metric(
        "Disease Probability",
        f"{probability * 100:.2f}%"
    )

    st.warning(
        "For educational/research purposes only. "
        "This is not a medical diagnosis."
    )
