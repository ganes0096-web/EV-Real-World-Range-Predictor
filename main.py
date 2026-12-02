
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
.stNumberInput input {
    background-color: #1e293b !important;
    color: #ffffff !important;
    border: 1px solid #475569 !important;
}
.stSelectbox div[data-baseweb="select"] {
    background-color: #1e293b !important;
    color: #ffffff !important;
}
.stSelectbox div[data-baseweb="select"] * {
    color: #ffffff !important;
}
.stNumberInput label,
.stSelectbox label,
.stMarkdown,
.stSubheader,
.stMetric label {
    color: #263b32 !important;
    font-weight: 600;
}
.stApp p,
.stApp span {
    color: #263b32;
}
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
    '<p class="subtitle">Estimate your EV driving range based on vehicle and driving conditions.</p>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("🚗 Enter Vehicle Details")

col1, col2, col3 = st.columns(3)

with col1:
    battery_capacity = st.number_input(
        "Battery Capacity (kWh)",
        min_value=1.0, max_value=30.0, value=3.0
    )

    motor_power = st.number_input(
        "Motor Power (kW)",
        min_value=0.5, max_value=30.0, value=3.0
    )

    vehicle_weight = st.number_input(
        "Vehicle Weight (kg)",
        min_value=50.0, max_value=500.0, value=120.0
    )

    avg_speed = st.number_input(
        "Average Driving Speed (km/h)",
        min_value=5.0, max_value=120.0, value=40.0
    )

with col2:
    temperature = st.number_input(
        "Ambient Temperature (°C)",
        min_value=-10.0, max_value=55.0, value=30.0
    )

    motor_efficiency = st.number_input(
        "Motor Efficiency (%)",
        min_value=50.0, max_value=100.0, value=90.0
    )

    passengers = st.number_input(
        "Passengers",
        min_value=1, max_value=2, value=1
    )

    battery_age = st.number_input(
        "Battery Age (years)",
        min_value=0.0, max_value=20.0, value=1.0
    )

with col3:
    battery_percentage = st.number_input(
        "Current Battery Charge (%)",
        min_value=1.0,
        max_value=100.0,
        value=10.0,
        step=1.0
    )

    ac_usage = st.selectbox(
        "AC / Extra Cooling Usage",
        [0, 1],
        format_func=lambda x: "Off" if x == 0 else "On"
    )

    terrain = st.selectbox("Terrain Type", [0, 1, 2])
    traffic = st.selectbox("Traffic Condition", [0, 1, 2])
    driving_style = st.selectbox("Driving Style", [0, 1, 2])

st.divider()

# Prediction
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

    # Predict full-charge range
    full_range = float(model.predict(input_data)[0])
    full_range = max(full_range, 0)

    # Estimate remaining range from current charge
    remaining_range = full_range * (battery_percentage / 100)

    st.markdown("### 🔋 Your EV Range Results")

    result1, result2 = st.columns(2)

    with result1:
        st.metric(
            "Estimated Range at 100% Charge",
            f"{full_range:.2f} km"
        )

    with result2:
        st.metric(
            f"Estimated Remaining Range at {battery_percentage:.0f}% Charge",
            f"{remaining_range:.2f} km"
        )

    # Range comparison chart
    fig, ax = plt.subplots(figsize=(8, 3))

    ax.barh(
        ["Full Battery", "Current Battery"],
        [full_range, remaining_range]
    )

    ax.set_xlabel("Estimated Range (km)")
    ax.set_title("EV Range Comparison")

    st.pyplot(fig)

    st.info(
        "This is an approximate machine-learning estimate. "
        "Actual range depends on battery condition, road conditions, "
        "temperature and riding behaviour."
    )
