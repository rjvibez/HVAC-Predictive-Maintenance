import streamlit as st
import joblib
import pandas as pd

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="HVAC Predictive Maintenance",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Load Model & Scaler
# -----------------------------
model = joblib.load("models/hvac_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("🏢 HVAC Dashboard")

st.sidebar.markdown("### About")
st.sidebar.info(
    """
This application predicts whether an HVAC unit is likely to fail
based on sensor readings using a Machine Learning model.
"""
)

st.sidebar.markdown("### Model")
st.sidebar.write("**Algorithm:** Random Forest Classifier")
st.sidebar.write("**Accuracy:** 97.5%")

# -----------------------------
# Header
# -----------------------------
st.title("🏢 HVAC Predictive Maintenance Dashboard")
st.write(
    "Predict HVAC equipment failures using Machine Learning based on sensor readings."
)

st.divider()

# -----------------------------
# Input Section
# -----------------------------
st.subheader("📋 Enter Sensor Information")

col1, col2 = st.columns(2)

with col1:

    unit_id = st.number_input(
        "Unit ID",
        min_value=1,
        value=1
    )

    season = st.selectbox(
        "Season",
        ["Autumn", "Spring", "Summer", "Winter"]
    )

    hour = st.slider(
        "Hour of Day",
        0,
        23,
        12
    )

    temperature = st.number_input(
        "Temperature (°C)",
        value=25.0
    )

    humidity = st.number_input(
        "Humidity (%)",
        value=50.0
    )

with col2:

    vibration = st.number_input(
        "Vibration (mm/s)",
        value=2.5
    )

    pressure = st.number_input(
        "Pressure (Pa)",
        value=101325.0
    )

    energy = st.number_input(
        "Energy (kWh)",
        value=10.0
    )

    runtime = st.number_input(
        "Runtime Hours",
        value=100.0
    )

st.divider()

# -----------------------------
# Prediction Button
# -----------------------------
predict = st.button(
    "🔍 Predict Failure",
    use_container_width=True
)

# -----------------------------
# Prediction
# -----------------------------
if predict:

    # Feature Engineering
    energy_per_hour = energy / (runtime + 1)
    pressure_temp_ratio = pressure / (temperature + 1)
    temp_rolling = temperature + 1

    # One Hot Encoding
    season_spring = 1 if season == "Spring" else 0
    season_summer = 1 if season == "Summer" else 0
    season_winter = 1 if season == "Winter" else 0

    # DataFrame (same order as training)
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

    # Prediction
    prediction = model.predict(input_scaled)[0]

    # Probability
    probability = model.predict_proba(input_scaled)[0][1]

    st.divider()

    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.error("⚠️ Failure Likely")
    else:
        st.success("✅ No Failure Expected")

    st.metric(
        label="Failure Probability",
        value=f"{probability:.2%}"
    )

    # Risk Level
    if probability < 0.30:
        risk = "🟢 Low"
    elif probability < 0.70:
        risk = "🟡 Medium"
    else:
        risk = "🔴 High"

    st.metric(
        label="Risk Level",
        value=risk
    )

    st.divider()

    # -----------------------------
    # Sensor Summary
    # -----------------------------
    st.subheader("📋 Sensor Summary")

    summary = pd.DataFrame({
        "Sensor": [
            "Unit ID",
            "Season",
            "Hour",
            "Temperature",
            "Humidity",
            "Vibration",
            "Pressure",
            "Energy",
            "Runtime Hours"
        ],
        "Value": [
            unit_id,
            season,
            hour,
            f"{temperature:.2f} °C",
            f"{humidity:.2f} %",
            f"{vibration:.2f} mm/s",
            f"{pressure:.2f} Pa",
            f"{energy:.2f} kWh",
            f"{runtime:.2f} hrs"
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    with st.expander("View Processed Model Input"):
        st.dataframe(
            input_data,
            use_container_width=True
        )

 

