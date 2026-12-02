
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

/* Input labels */
.stNumberInput label,
.stSelectbox label {
    color: #263b32 !important;
    font-weight: 600;
}

/* Input focus */
.stNumberInput input:focus {
    border: 1px solid #087f5b !important;
    box-shadow: 0 0 0 1px #087f5b !important;
}
</style>
""", unsafe_allow_html=True)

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
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="main-title">🔋 EV Real-World Range Predictor</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Smart electric vehicle range estimation using Machine Learning</div>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("🚗 Vehicle Information")

col1, col2 = st.columns(2)

with col1:
    battery = st.number_input("Battery Capacity (kWh)", 1.0, 200.0, 60.0)
    motor = st.number_input("Motor Power (kW)", 1.0, 500.0, 100.0)
    weight = st.number_input("Vehicle Weight (kg)", 500.0, 5000.0, 1800.0)
    speed = st.number_input("Average Speed (km/h)", 1.0, 150.0, 50.0)
    temperature = st.number_input("Temperature (°C)", -20.0, 60.0, 25.0)
    efficiency = st.number_input("Motor Efficiency (%)", 1.0, 100.0, 90.0)

with col2:
    passengers = st.number_input("Passengers", 1, 10, 2)
    battery_age = st.number_input("Battery Age (years)", 0.0, 30.0, 1.0)
    terrain = st.selectbox("Terrain Type (dataset code)", [0, 1, 2])
    traffic = st.selectbox("Traffic Condition (dataset code)", [0, 1, 2])
    driving = st.selectbox("Driving Style (dataset code)", [0, 1, 2])
    ac = st.selectbox("AC Usage", [0, 1],
                      format_func=lambda x: "Off" if x == 0 else "On")

st.divider() 

# Prediction
if st.button("⚡ Predict EV Range", use_container_width=True):

    input_data = pd.DataFrame([{
        "battery_capacity_kWh": battery,
        "motor_power_kW": motor,
        "vehicle_weight_kg": weight,
        "avg_driving_speed_kmh": speed,
        "ambient_temperature_C": temperature,
        "motor_efficiency_pct": efficiency,
        "passengers": passengers,
        "battery_age_years": battery_age,
        "terrain_type": terrain,
        "traffic_condition": traffic,
        "driving_style": driving,
        "ac_usage": ac
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction Generated Successfully!")

    st.markdown("### 📊 Prediction Dashboard")

    result_col, info_col = st.columns(2)

    with result_col:
        st.metric(
            label="Predicted Driving Range",
            value=f"{prediction:.2f} km"
        )

    with info_col:
        st.metric(
            label="Battery Capacity",
            value=f"{battery:.1f} kWh"
        )

    # Range visualization
    st.subheader("📈 Predicted Range Visualization")

    fig, ax = plt.subplots(figsize=(9, 2.5))

    ax.barh(
        ["Predicted Range"],
        [prediction],
        color="#087f5b"
    )

    ax.set_xlabel("Distance (km)")
    ax.set_xlim(0, max(500, prediction * 1.15))
    ax.grid(axis="x", alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)

    # Vehicle summary
    st.subheader("🚘 Vehicle Input Summary")

    st.dataframe(
        input_data.T.rename(columns={0: "Input Value"}),
        use_container_width=True
    )

    st.caption(
        "Note: This is an ML-based estimate, not a guaranteed real-world range."
    )

st.divider()

st.markdown(
    "### 🌱 Green Mobility | Machine Learning Project"
)
st.caption("Developed using Python, Pandas, Scikit-learn and Streamlit.")

