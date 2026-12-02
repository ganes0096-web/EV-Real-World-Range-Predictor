
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="EV Range Predictor",
    page_icon="🔋",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("model/ev_range_model.pkl")

model = load_model()


# Custom design
st.markdown("""
<style>
.stApp {
    background-color: #f4f8f5;
}

.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #087f5b;
}

.subtitle {
    color: #52665d;
    font-size: 17px;
}

.result-card {
    background-color: #e0f5e9;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
}

/* Dark number input boxes */
.stNumberInput input {
    background-color: #1e293b !important;
    color: #ffffff !important;
    border: 1px solid #475569 !important;
}

/* Dark dropdown boxes */
.stSelectbox div[data-baseweb="select"] {
    background-color: #1e293b !important;
    color: #ffffff !important;
}

/* Dropdown selected text */
.stSelectbox div[data-baseweb="select"] * {
    color: #ffffff !important;
}

/* Input labels and vehicle information text */
.stNumberInput label,
.stSelectbox label,
.stMarkdown,
.stSubheader,
.stMetric label {
    color: #263b32 !important;
    font-weight: 600;
}

/* General text */
.stApp p,
.stApp span {
    color: #263b32;
}

/* Input focus */
.stNumberInput input:focus {
    border: 1px solid #087f5b !important;
    box-shadow: 0 0 0 1px #087f5b !important;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="main-title">🔋 EV Real-World Range Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Predict the estimated real-world driving range of an electric vehicle.</p>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("🚗 Enter Vehicle Details")

col1, col2, col3 = st.columns(3)

with col1:
    battery_capacity = st.number_input("Battery Capacity (kWh)", min_value=10.0, max_value=200.0, value=60.0)
    motor_power = st.number_input("Motor Power (kW)", min_value=10.0, max_value=500.0, value=100.0)
    vehicle_weight = st.number_input("Vehicle Weight (kg)", min_value=500.0, max_value=4000.0, value=1500.0)
    avg_speed = st.number_input("Average Driving Speed (km/h)", min_value=10.0, max_value=150.0, value=60.0)

with col2:
    temperature = st.number_input("Ambient Temperature (°C)", min_value=-10.0, max_value=55.0, value=25.0)
    motor_efficiency = st.number_input("Motor Efficiency (%)", min_value=50.0, max_value=100.0, value=90.0)
    passengers = st.number_input("Passengers", min_value=1, max_value=8, value=2)
    battery_age = st.number_input("Battery Age (years)", min_value=0.0, max_value=20.0, value=1.0)

with col3:
    ac_usage = st.selectbox("AC Usage", [0, 1], format_func=lambda x: "Off" if x == 0 else "On")
    terrain = st.selectbox("Terrain Type", [0, 1, 2])
    traffic = st.selectbox("Traffic Condition", [0, 1, 2])
    driving_style = st.selectbox("Driving Style", [0, 1, 2])

st.divider()

if st.button("🔍 Predict EV Range", type="primary", use_container_width=True):
    input_data = pd.DataFrame([{
        "battery_capacity_kWh": battery_capacity,
        "motor_power_kW": motor_power,
        "vehicle_weight_kg": vehicle_weight,
        "avg_driving_speed_kmh": avg_speed,
        "ambient_temperature_C": temperature,
        "motor_efficiency_pct": motor_efficiency,
        "passengers": passengers,
        "battery_age_years": battery_age,
        "ac_usage": ac_usage,
        "terrain_type": terrain,
        "traffic_condition": traffic,
        "driving_style": driving_style
    }])

    prediction = model.predict(input_data)[0]

    st.markdown("### Estimated Real-World Range")
    st.metric("Predicted Range", f"{prediction:.2f} km")

    fig, ax = plt.subplots()
    ax.barh(["Predicted Range"], [prediction])
    ax.set_xlabel("Range (km)")
    ax.set_title("EV Range Prediction")
    st.pyplot(fig)

    st.info("This is a machine-learning estimate, not a guaranteed real-world driving range.")
