
import streamlit as st
import pandas as pd
import joblib
from datetime import date

# Load trained model
model = joblib.load("linear_regression_model.pkl")

st.set_page_config(
    page_title="EV Charging Demand Predictor",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ EV Charging Demand Prediction")
st.write("Predict EV charging demand using Machine Learning.")

st.subheader("Enter Charging Time Details")

selected_date = st.date_input("Select Date", date.today())
hour = st.slider("Select Hour", 0, 23, 12)

# Feature engineering
day_of_week = selected_date.weekday()
month = selected_date.month
day = selected_date.day
is_weekend = 1 if day_of_week >= 5 else 0

input_data = pd.DataFrame([{
    "Hour": hour,
    "DayOfWeek": day_of_week,
    "Month": month,
    "Day": day,
    "IsWeekend": is_weekend
}])

if st.button("Predict Charging Demand"):
    prediction = model.predict(input_data)[0]
    prediction = max(0, prediction)

    st.success("Prediction completed!")
    st.metric(
        "Predicted Recorded Demand",
        f"{prediction:.2f}"
    )

    st.caption(
        "This prediction estimates demand using the time-based "
        "features learned from historical charging records."
    )
