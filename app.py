import streamlit as st
import joblib
import pandas as pd

# -----------------------------
# Load Model and Scaler
# -----------------------------
model = joblib.load("models/hvac_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# -----------------------------
# Streamlit Page
# -----------------------------
st.set_page_config(
    page_title="HVAC Predictive Maintenance",
    page_icon="🔧",
    layout="centered"
)

st.title("🔧 HVAC Predictive Maintenance")
st.write("Predict whether an HVAC unit is likely to fail based on sensor readings.")

st.markdown("---")

# -----------------------------
# User Inputs
# -----------------------------
unit_id = st.number_input("Unit ID", min_value=1, value=1)

season = st.selectbox(
    "Season",
    ["Autumn", "Spring", "Summer", "Winter"]
)

hour = st.slider("Hour of Day", 0, 23, 12)

temperature = st.number_input("Temperature (°C)", value=25.0)

humidity = st.number_input("Humidity (%)", value=50.0)

vibration = st.number_input("Vibration (mm/s)", value=2.5)

pressure = st.number_input("Pressure (Pa)", value=101325.0)

energy = st.number_input("Energy (kWh)", value=10.0)

runtime = st.number_input("Runtime Hours", value=100.0)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict"):

    # Feature Engineering (must match notebook)
    energy_per_hour = energy / (runtime + 1)
    pressure_temp_ratio = pressure / (temperature + 1)
    temp_rolling = temperature + 1

    # One-Hot Encoding
    season_spring = 1 if season == "Spring" else 0
    season_summer = 1 if season == "Summer" else 0
    season_winter = 1 if season == "Winter" else 0

    # Create DataFrame in EXACT training order
    input_data = pd.DataFrame([[
        unit_id,
        hour,
        temperature,
        humidity,
        vibration,
        pressure,
        energy,
        runtime,
        energy_per_hour,
        pressure_temp_ratio,
        temp_rolling,
        season_spring,
        season_summer,
        season_winter
    ]], columns=[
        "Unit_ID",
        "Hour_of_Day",
        "Temperature_C",
        "Humidity_pct",
        "Vibration_mms",
        "Pressure_Pa",
        "Energy_kWh",
        "Runtime_Hours",
        "Energy_per_Hour",
        "Pressure_Temp_Ratio",
        "Temp_Rolling",
        "Season_Spring",
        "Season_Summer",
        "Season_Winter"
    ])

    # Scale
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    # Probability
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ Failure Likely")
    else:
        st.success("✅ No Failure Expected")

    st.write(f"**Failure Probability:** {probability:.2%}")

    # Display input values
    with st.expander("View Input Data"):
        st.dataframe(input_data)