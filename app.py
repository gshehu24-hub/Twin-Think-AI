import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from src.preprocessing import prepare_features

st.set_page_config(
    page_title="Smart City Traffic Stress",
    page_icon="🚦",
    layout="wide"
)

model_path = Path(__file__).parent / "models" / "stress_model_20_features.joblib"
model = joblib.load(model_path)

st.title("🚦 Smart City Traffic Stress Prediction")
st.caption("Twin Think AI | Gresa Shehu & Asja Lleshi")

st.divider()

input_column, result_column = st.columns([1, 1])

with input_column:

    st.subheader("Driving Conditions")

    with st.form("prediction_form"):

        traffic_density = st.slider("Traffic Density (vehicles/km)", 10, 119, 65)

        horn_events = st.slider("Horn Events per Minute", 0.0, 24.86, 8.82)

        avg_speed = st.slider("Average Speed (km/h)", 13.86, 90.0, 54.26)

        signal_wait = st.slider("Signal Wait Time (seconds)", 5.0, 74.5, 37.22)

        road_quality = st.slider("Road Quality Score", 1.0, 10.0, 7.0)

        weather = st.selectbox("Weather Condition", ["Clear", "Foggy", "Hot", "Rainy"])

        experience = st.selectbox(
            "Driver Experience",
            ["Beginner", "Intermediate", "Expert"]
        )

        predict_button = st.form_submit_button(
            "Predict Stress Index",
            type="primary"
        )

with result_column:

    st.subheader("Prediction Result")

    if predict_button:

        input_data = pd.DataFrame({
            "traffic_density": [traffic_density],
            "horn_events_per_min": [horn_events],
            "avg_speed": [avg_speed],
            "signal_wait_time": [signal_wait],
            "road_quality_score": [road_quality],
            "weather_condition": [weather],
            "driver_experience_level": [experience]
        })

        prepared_data = prepare_features(input_data)

        prediction = model.predict(prepared_data)[0]
        prediction = max(0.0, min(100.0, float(prediction)))

        st.metric("Predicted Stress Index", f"{prediction:.2f} / 100")
        st.progress(prediction / 100)

    else:
        st.info("Enter the driving conditions and click Predict Stress Index.")

    st.divider()

    st.subheader("Model Information")
    st.write("Linear Regression + Feature Engineering")

    metric_column1, metric_column2 = st.columns(2)

    metric_column1.metric("Kaggle Public RMSE", "4.86240")
    metric_column2.metric("Cross-validation RMSE", "4.8658")
    metric_column1.metric("Validation RMSE", "4.8343")
    metric_column2.metric("Validation MAE", "3.8578")
    metric_column1.metric("Validation R²", "0.9131")

    st.caption("Trained on 35,000 samples with 20 features.")

st.divider()

st.caption("This model was trained on synthetic data for academic purposes.")
