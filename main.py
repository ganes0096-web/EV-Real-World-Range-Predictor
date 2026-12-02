
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="EV Range Predictor",
    page_icon="🔋",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("model/ev_range_model.pkl")


model = load_model()


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_training_data():
    path = Path("dataset/india_ev_range_dataset.csv")

    if path.exists():
        return pd.read_csv(path)

    return None


training_data = load_training_data()


# --------------------------------------------------
# VEHICLE PROFILES
# --------------------------------------------------

vehicle_profiles = {
    "Electric Scooter": {
        "battery": (1, 10, 3),
        "motor": (0.5, 15, 3),
        "weight": (50, 250, 120),
        "speed": (5, 80, 35),
        "passengers": (1, 2, 1)
    },

    "Electric Motorcycle": {
        "battery": (1, 30, 5),
        "motor": (1, 40, 5),
        "weight": (70, 350, 160),
        "speed": (5, 120, 50),
        "passengers": (1, 2, 1)
    },

    "Electric Car": {
        "battery": (10, 200, 60),
        "motor": (10, 500, 100),
        "weight": (500, 5000, 1800),
        "speed": (5, 150, 60),
        "passengers": (1, 8, 2)
    },

    "Electric Van": {
        "battery": (15, 300, 100),
        "motor": (15, 600, 150),
        "weight": (1000, 10000, 3000),
        "speed": (5, 130, 50),
        "passengers": (1, 15, 5)
    },

    "Electric Bus": {
        "battery": (50, 600, 250),
        "motor": (50, 1000, 300),
        "weight": (5000, 30000, 12000),
        "speed": (5, 100, 40),
        "passengers": (1, 80, 30)
    }
}


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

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

/* NUMBER INPUT DESIGN */

.stNumberInput input {
    background-color: #1e293b !important;
    color: white !important;
    border: 1px solid #475569 !important;
}

/* SELECT BOX DESIGN */

.stSelectbox div[data-baseweb="select"] {
    background-color: #1e293b !important;
    color: white !important;
}

.stSelectbox div[data-baseweb="select"] * {
    color: white !important;
}

/* LABEL DESIGN */

.stNumberInput label,
.stSelectbox label,
.stSubheader,
.stMetric label {
    color: #263b32 !important;
    font-weight: 600;
}

.stNumberInput input:focus {
    border: 1px solid #087f5b !important;
    box-shadow: 0 0 0 1px #087f5b !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🔋 EV Range Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">'
    'Machine Learning Based Electric Vehicle Range Estimation System'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# VEHICLE SELECTION
# --------------------------------------------------

st.subheader("🚗 Select Your Electric Vehicle")

vehicle_type = st.selectbox(
    "Vehicle Category",
    list(vehicle_profiles.keys())
)

profile = vehicle_profiles[vehicle_type]


# LARGE AND CLEAR VEHICLE SELECTION BOX

st.markdown(
    f"""
    <div style="
        background-color: #d1fae5;
        color: #065f46 !important;
        padding: 20px;
        border-radius: 12px;
        font-size: 28px;
        font-weight: 800;
        border: 2px solid #10b981;
        margin: 15px 0;
    ">
        🚘 Selected Vehicle Category: {vehicle_type}
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(
    "Enter your vehicle specifications below to estimate its driving range."
)


# --------------------------------------------------
# VEHICLE INPUTS
# --------------------------------------------------

st.subheader("⚙️ Vehicle Specifications")

col1, col2, col3 = st.columns(3)

with col1:

    battery_capacity = st.number_input(
        "Battery Capacity (kWh)",
        min_value=float(profile["battery"][0]),
        max_value=float(profile["battery"][1]),
        value=float(profile["battery"][2]),
        key=f"{vehicle_type}_battery"
    )

    motor_power = st.number_input(
        "Motor Power (kW)",
        min_value=float(profile["motor"][0]),
        max_value=float(profile["motor"][1]),
        value=float(profile["motor"][2]),
        key=f"{vehicle_type}_motor"
    )

    vehicle_weight = st.number_input(
        "Vehicle Weight (kg)",
        min_value=1.0,
        max_value=100000.0,
        value=float(profile["weight"][2]),
        step=10.0,
        key=f"{vehicle_type}_weight"
    )

    avg_speed = st.number_input(
        "Average Driving Speed (km/h)",
        min_value=float(profile["speed"][0]),
        max_value=float(profile["speed"][1]),
        value=float(profile["speed"][2]),
        key=f"{vehicle_type}_speed"
    )


with col2:

    temperature = st.number_input(
        "Ambient Temperature (°C)",
        min_value=-10.0,
        max_value=55.0,
        value=25.0
    )

    motor_efficiency = st.number_input(
        "Motor Efficiency (%)",
        min_value=50.0,
        max_value=100.0,
        value=90.0
    )

    passengers = st.number_input(
        "Number of Passengers",
        min_value=int(profile["passengers"][0]),
        max_value=int(profile["passengers"][1]),
        value=int(profile["passengers"][2]),
        key=f"{vehicle_type}_passengers"
    )

    battery_age = st.number_input(
        "Battery Age (years)",
        min_value=0.0,
        max_value=20.0,
        value=1.0
    )


with col3:

    battery_percentage = st.number_input(
        "Current Battery Charge (%)",
        min_value=1.0,
        max_value=100.0,
        value=100.0,
        step=1.0
    )

    ac_usage = st.selectbox(
        "AC / Auxiliary Cooling Usage",
        [0, 1],
        format_func=lambda x: "Off" if x == 0 else "On"
    )

    terrain = st.selectbox(
        "Terrain Code",
        [0, 1, 2]
    )

    traffic = st.selectbox(
        "Traffic Code",
        [0, 1, 2]
    )

    driving_style = st.selectbox(
        "Driving Style Code",
        [0, 1, 2]
    )


st.divider()


# --------------------------------------------------
# TRAINING RANGE VALIDATION
# --------------------------------------------------

def check_training_ranges(input_data):

    if training_data is None:
        return [
            "Training dataset not found. Range validation unavailable."
        ]

    warnings = []

    column_mapping = {
        "battery_capacity_kWh": "battery_capacity_kWh",
        "motor_power_kW": "motor_power_kW",
        "vehicle_weight_kg": "vehicle_weight_kg",
        "avg_driving_speed_kmh": "avg_driving_speed_kmh",
        "ambient_temperature_C": "ambient_temperature_C",
        "motor_efficiency_pct": "motor_efficiency_pct",
        "passengers": "passengers",
        "battery_age_years": "battery_age_years",
        "ac_usage": "ac_usage",
        "terrain_type": "terrain_type",
        "traffic_condition": "traffic_condition",
        "driving_style": "driving_style"
    }

    for model_column, data_column in column_mapping.items():

        if data_column not in training_data.columns:
            continue

        values = pd.to_numeric(
            training_data[data_column],
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        minimum = values.min()
        maximum = values.max()

        entered_value = input_data.iloc[0][model_column]

        if entered_value < minimum or entered_value > maximum:

            warnings.append(
                f"{model_column}: entered value {entered_value} "
                f"is outside the dataset range "
                f"({minimum} to {maximum})."
            )

    return warnings


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button(
    "🔍 Predict EV Range",
    type="primary",
    use_container_width=True
):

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

    try:

        # CHECK DATASET RANGES

        warnings = check_training_ranges(input_data)

        # FULL BATTERY PREDICTION

        full_range = float(
            model.predict(input_data)[0]
        )

        if full_range <= 0:
            st.error("Invalid range prediction from the model.")
            st.stop()

        # REMAINING RANGE

        remaining_range = (
            full_range * battery_percentage / 100
        )

        # --------------------------------------------------
        # RESULTS
        # --------------------------------------------------

        st.markdown("## 📊 Prediction Results")

        result1, result2 = st.columns(2)

        with result1:

            st.metric(
                "Estimated Range at 100% Charge",
                f"{full_range:.2f} km"
            )

        with result2:

            st.metric(
                f"Estimated Range at {battery_percentage:.0f}% Charge",
                f"{remaining_range:.2f} km"
            )

        st.divider()

        # --------------------------------------------------
        # VEHICLE SUMMARY
        # --------------------------------------------------

        st.subheader("🚘 Vehicle Summary")

        summary1, summary2, summary3 = st.columns(3)

        summary1.metric(
            "Vehicle Category",
            vehicle_type
        )

        summary2.metric(
            "Battery Capacity",
            f"{battery_capacity} kWh"
        )

        summary3.metric(
            "Vehicle Weight",
            f"{vehicle_weight} kg"
        )

        # --------------------------------------------------
        # CHART
        # --------------------------------------------------

        st.subheader("📈 Range Comparison")

        fig, ax = plt.subplots(figsize=(9, 4))

        labels = [
            "Full Battery Range",
            "Current Battery Range"
        ]

        values = [
            full_range,
            remaining_range
        ]

        bars = ax.barh(labels, values)

        ax.set_xlabel("Estimated Range (km)")
        ax.set_title("EV Range Prediction")

        for bar in bars:

            width = bar.get_width()

            ax.text(
                width,
                bar.get_y() + bar.get_height() / 2,
                f" {width:.2f} km",
                va="center"
            )

        st.pyplot(fig)
        plt.close(fig)

        # --------------------------------------------------
        # VALIDATION MESSAGES
        # --------------------------------------------------

        if warnings:

            st.warning(
                "Some inputs are outside the dataset's training ranges. "
                "Treat this prediction as experimental."
            )

            with st.expander("View input validation details"):

                for warning in warnings:
                    st.write("- " + warning)

        else:

            st.info(
                "Inputs are within the observed dataset ranges. "
                "This does not guarantee prediction accuracy."
            )

        # --------------------------------------------------
        # DISCLAIMER
        # --------------------------------------------------

        st.info(
            "Remaining range is estimated by multiplying the "
            "full-charge prediction by the current battery percentage. "
            "Actual range may differ."
        )

        st.caption(
            "This research model has not been independently validated "
            "for every vehicle category."
        )

    except Exception as error:

        st.error(f"Prediction error: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "EV Range Predictor | Machine Learning Project | "
    "Python • Pandas • Scikit-learn • Streamlit"
)
