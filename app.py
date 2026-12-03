
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

# Load trained models
linear_model = joblib.load("models/linear_regression_model.pkl")
rf_model = joblib.load("models/random_forest_model.pkl")

# Application title
st.title("🎓 Student Performance Prediction System")

st.write(
    "Enter student details below to predict their expected "
    "final academic performance."
)

st.divider()

# Student input fields
st.subheader("Enter Student Information")

attendance = st.slider(
    "Attendance (%)",
    min_value=0,
    max_value=100,
    value=80
)

study_hours = st.number_input(
    "Daily Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=4.0,
    step=0.5
)

previous_score = st.number_input(
    "Previous Academic Score",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

semester_score = st.number_input(
    "Previous Semester Score",
    min_value=0.0,
    max_value=100.0,
    value=78.0
)

# Prepare input data
input_data = pd.DataFrame({
    "Attendance": [attendance],
    "Study_Hours": [study_hours],
    "Previous_Academic_Score": [previous_score],
    "Previous_Semester_Score": [semester_score]
})

st.divider()

# Prediction button
if st.button("Predict Student Performance", type="primary"):

    linear_prediction = linear_model.predict(input_data)[0]
    rf_prediction = rf_model.predict(input_data)[0]

    # Keep displayed predictions within the score range
    linear_prediction = max(0, min(100, linear_prediction))
    rf_prediction = max(0, min(100, rf_prediction))

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Linear Regression",
            f"{linear_prediction:.2f}/100"
        )

    with col2:
        st.metric(
            "Random Forest",
            f"{rf_prediction:.2f}/100"
        )

    # Display average prediction
    average_prediction = (
        linear_prediction + rf_prediction
    ) / 2

    st.success(
        f"Average Predicted Score: {average_prediction:.2f}/100"
    )

    if average_prediction >= 85:
        st.info("Performance Category: Excellent")
    elif average_prediction >= 70:
        st.info("Performance Category: Good")
    elif average_prediction >= 50:
        st.info("Performance Category: Average")
    else:
        st.warning("Performance Category: Needs Improvement")

    st.caption(
        "Note: Predictions are experimental and based on a small "
        "synthetic dataset. They are not validated for real academic decisions."
    )
