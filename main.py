import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="EV Range Predictor | EV Assistant",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==================================================
# LOAD MODEL AND DATASET
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load("model/ev_range_model.pkl")


@st.cache_data
def load_training_data():
    path = Path("dataset/india_ev_range_dataset.csv")

    if path.exists():
        return pd.read_csv(path)

    return None


try:
    model = load_model()
    model_error = None
except Exception as error:
    model = None
    model_error = str(error)

training_data = load_training_data()

# ==================================================
# VEHICLE PROFILES
# ==================================================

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

# ==================================================
# EV ASSISTANT QUESTIONS AND ANSWERS
# ==================================================

ev_questions = {

    "General EV Questions": {

        "What is an Electric Vehicle (EV)?":
            "An Electric Vehicle (EV) uses an electric motor and "
            "battery for movement instead of relying only on a "
            "petrol or diesel engine.",

        "How does an Electric Vehicle work?":
            "The battery stores electrical energy and supplies "
            "it to the electric motor. The motor converts this "
            "energy into mechanical power to rotate the wheels.",

        "What are the main types of Electric Vehicles?":
            "The three common types are Battery Electric Vehicles "
            "(BEV), Hybrid Electric Vehicles (HEV), and Plug-in "
            "Hybrid Electric Vehicles (PHEV).",

        "What are the advantages of Electric Vehicles?":
            "EVs produce no tailpipe emissions, have fewer moving "
            "parts than conventional vehicles, and generally need "
            "less routine maintenance.",

        "How is an Electric Vehicle charged?":
            "An EV is charged by connecting it to a compatible "
            "home charger or public charging station. Charging "
            "time depends on battery size and charger power.",

        "What is regenerative braking?":
            "Regenerative braking recovers some energy when the "
            "vehicle slows down and sends it back to the battery.",

        "What is the difference between kW and kWh?":
            "kW (kilowatt) measures power, such as motor power. "
            "kWh (kilowatt-hour) measures energy, such as battery "
            "capacity.",

        "What is EV range?":
            "EV range is the estimated distance an electric vehicle "
            "can travel using the available battery charge."
    },

    "EV Predictor Questions": {

        "What is battery capacity?":
            "Battery capacity tells you how much energy your "
            "vehicle's battery can store. It is measured in kWh. "
            "A higher capacity can generally support a longer range.",

        "What is battery percentage?":
            "Battery percentage shows how much charge is left "
            "in your battery. For example, 10% means approximately "
            "one-tenth of the battery's charge remains.",

        "What is battery age?":
            "Battery age is the number of years your battery has "
            "been in use. Battery performance may change as it gets older.",

        "What is motor efficiency?":
            "Motor efficiency describes how effectively the motor "
            "converts electrical energy into movement. It is "
            "expressed as a percentage.",

        "What is motor power?":
            "Motor power tells you how much power the electric "
            "motor can provide. It is measured in kW.",

        "What is vehicle weight?":
            "Vehicle weight is the approximate weight of your "
            "electric vehicle. A heavier vehicle may require "
            "more energy to move.",

        "What is average driving speed?":
            "Average driving speed is the usual speed at which "
            "you travel. It is measured in km/h and can affect "
            "energy consumption.",

        "Why does the number of passengers matter?":
            "More passengers increase the total weight of the "
            "vehicle. This may increase the energy needed for travel.",

        "Why does outside temperature matter?":
            "Very hot or cold weather can affect battery performance "
            "and the energy used by heating or cooling systems.",

        "Does AC or cooling affect EV range?":
            "Yes. Air conditioning and cooling use electrical energy "
            "from the battery, which may reduce the available range.",

        "How does road type affect EV range?":
            "Hilly roads may require more energy because the vehicle "
            "has to climb slopes. Flat roads generally require less "
            "energy for the same journey.",

        "How do traffic and driving style affect EV range?":
            "Heavy traffic and frequent acceleration can increase "
            "energy consumption. Smooth driving and steady speeds "
            "may help improve efficiency."
    }
}

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background: #f3f7f5;
    color: #172b24;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

h1, h2, h3, h4, p, label {
    color: #20352c;
}

h1 {
    font-weight: 800 !important;
}

h2, h3 {
    font-weight: 750 !important;
}

/* SECTION HEADINGS */

.section-heading {
    color: #075b42;
    font-size: 23px;
    font-weight: 800;
    margin-top: 12px;
    margin-bottom: 15px;
}

/* VEHICLE BANNER */

.vehicle-banner {
    background: #d1fae5;
    border: 2px solid #10b981;
    border-radius: 14px;
    padding: 18px 22px;
    margin-top: 12px;
    margin-bottom: 12px;
}

.vehicle-banner .small-label {
    color: #065f46;
    font-size: 13px;
    font-weight: 700;
}

.vehicle-banner .vehicle-name {
    color: #064e3b;
    font-size: 27px;
    font-weight: 850;
    margin-top: 5px;
}

/* INPUTS */

.stSelectbox label,
.stNumberInput label {
    color: #263b32 !important;
    font-weight: 700 !important;
    font-size: 14px !important;
}

.stNumberInput input {
    background-color: white !important;
    color: #172b24 !important;
    border: 1px solid #b8c9c0 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    min-height: 42px;
}

.stSelectbox div[data-baseweb="select"] {
    background-color: white !important;
    border-radius: 9px !important;
}

.stSelectbox div[data-baseweb="select"] * {
    color: #172b24 !important;
}

div[data-baseweb="popover"],
div[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: white !important;
}

li[role="option"] {
    background-color: white !important;
    color: #172b24 !important;
}

li[role="option"]:hover {
    background-color: #d1fae5 !important;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(110deg, #047857, #059669);
    color: white !important;
    border: none;
    border-radius: 11px;
    height: 52px;
    font-size: 17px;
    font-weight: 800;
    box-shadow: 0 4px 12px rgba(4, 120, 87, 0.2);
}

.stButton > button:hover {
    background: #065f46;
    color: white !important;
}

/* RESULT CARDS */

.result-banner {
    background: linear-gradient(120deg, #064e3b, #059669);
    padding: 22px;
    border-radius: 15px;
    margin-bottom: 15px;
}

.result-banner h3 {
    color: white !important;
    font-size: 16px;
    margin: 0;
}

.result-banner .range-value {
    color: white !important;
    font-size: 38px;
    font-weight: 850;
    margin-top: 8px;
}

.result-banner p {
    color: #d1fae5 !important;
    margin: 0;
}

/* SUMMARY */

.summary-card {
    background: white;
    border: 1px solid #d5e5dc;
    border-radius: 12px;
    padding: 18px;
    min-height: 105px;
    box-shadow: 0 3px 10px rgba(20, 60, 40, 0.04);
}

.summary-label {
    color: #61756b;
    font-size: 12px;
    font-weight: 750;
    text-transform: uppercase;
}

.summary-value {
    color: #075b42;
    font-size: 21px;
    font-weight: 850;
    margin-top: 9px;
    overflow-wrap: anywhere;
}

/* MESSAGES */

.disclaimer-card {
    background-color: #e0f2fe;
    border-left: 6px solid #0284c7;
    border-radius: 10px;
    padding: 18px;
    margin-top: 18px;
    color: #0c3b58;
    font-size: 15px;
    font-weight: 600;
    line-height: 1.7;
}

.warning-card {
    background-color: #fff7ed;
    border-left: 6px solid #ea580c;
    border-radius: 10px;
    padding: 18px;
    margin-top: 15px;
    margin-bottom: 12px;
    color: #7c2d12;
    font-size: 15px;
    font-weight: 650;
    line-height: 1.7;
}

.success-card {
    background-color: #dcfce7;
    border-left: 6px solid #16a34a;
    border-radius: 10px;
    padding: 18px;
    margin-top: 15px;
    color: #14532d;
    font-size: 15px;
    font-weight: 650;
    line-height: 1.7;
}

/* EV ASSISTANT */

.assistant-brand {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 17px;
    background: linear-gradient(135deg, #064e3b, #087f5b);
    border-radius: 16px;
    margin-bottom: 18px;
    box-shadow: 0 5px 15px rgba(6, 78, 59, 0.15);
}

.assistant-logo {
    width: 58px;
    height: 58px;
    min-width: 58px;
    border-radius: 17px;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 31px;
}

.assistant-name {
    font-size: 21px;
    font-weight: 850;
    color: white !important;
    letter-spacing: 0.3px;
}

.assistant-tagline {
    font-size: 12px;
    color: #d1fae5 !important;
    margin-top: 4px;
}

.assistant-intro {
    background: #ecfdf5;
    border: 1px solid #bbf7d0;
    border-radius: 12px;
    padding: 13px;
    margin-bottom: 15px;
    color: #065f46;
    font-size: 13px;
    line-height: 1.6;
}

.assistant-section-title {
    color: #064e3b;
    font-size: 14px;
    font-weight: 800;
    margin-top: 10px;
    margin-bottom: 8px;
}

.assistant-answer {
    background: #ecfdf5;
    border-left: 4px solid #059669;
    border-radius: 10px;
    padding: 13px;
    margin-top: 5px;
    margin-bottom: 13px;
    color: #164e38;
    font-size: 13px;
    line-height: 1.7;
}

.assistant-question {
    background: #f1f5f9;
    border-radius: 10px;
    padding: 11px;
    margin-top: 8px;
    margin-bottom: 5px;
    color: #263b32;
    font-size: 13px;
}

/* FLOATING ASSISTANT BUTTON */

div[data-testid="stPopover"] {
    position: fixed !important;
    right: 25px !important;
    bottom: 25px !important;
    z-index: 999999 !important;
}

div[data-testid="stPopover"] > button {
    background: linear-gradient(135deg, #064e3b, #10b981) !important;
    color: white !important;
    border: 3px solid white !important;
    border-radius: 50% !important;
    width: 65px !important;
    height: 65px !important;
    min-height: 65px !important;
    font-size: 27px !important;
    font-weight: 800 !important;
    box-shadow: 0 5px 20px rgba(0, 70, 45, 0.35) !important;
    padding: 0 !important;
    transition: 0.2s ease !important;
}

div[data-testid="stPopover"] > button:hover {
    background: #047857 !important;
    transform: scale(1.08);
}

/* FOOTER */

.footer {
    text-align: center;
    color: #40594c;
    font-size: 13px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# FLOATING EV ASSISTANT
# ==================================================

if "ev_chat_history" not in st.session_state:
    st.session_state.ev_chat_history = []

with st.popover("🤖", help="Chat with EV Assistant"):

    st.markdown("""
    <div class="assistant-brand">
        <div class="assistant-logo">⚡</div>
        <div>
            <div class="assistant-name">EV Assistant</div>
            <div class="assistant-tagline">
                Intelligent Electric Vehicle Guide
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="assistant-intro">
        👋 <b>Hello! Welcome to EV Assistant.</b><br><br>
        I can help you understand electric vehicles,
        batteries, charging and your EV range prediction.
        Select a question below to get started.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="assistant-section-title">CHOOSE A TOPIC</div>',
        unsafe_allow_html=True
    )

    selected_category = st.selectbox(
        "Category",
        list(ev_questions.keys()),
        key="floating_ev_category"
    )

    selected_question = st.selectbox(
        "Your question",
        list(ev_questions[selected_category].keys()),
        key="floating_ev_question"
    )

    if st.button(
        "✦ Ask EV Assistant",
        width="stretch",
        key="floating_ev_ask"
    ):

        answer = ev_questions[selected_category][selected_question]

        st.session_state.ev_chat_history.append({
            "question": selected_question,
            "answer": answer
        })

    if st.session_state.ev_chat_history:

        st.divider()

        st.markdown(
            '<div class="assistant-section-title">YOUR CONVERSATION</div>',
            unsafe_allow_html=True
        )

        for chat in st.session_state.ev_chat_history[-5:]:

            st.markdown(
                f'<div class="assistant-question"><b>You</b><br>'
                f'{chat["question"]}</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f'<div class="assistant-answer"><b>⚡ EV Assistant</b><br>'
                f'{chat["answer"]}</div>',
                unsafe_allow_html=True
            )

        if st.button(
            "🗑️ Clear Conversation",
            width="stretch",
            key="floating_ev_clear"
        ):
            st.session_state.ev_chat_history = []
            st.rerun()

    else:
        st.info("Choose a question above to start chatting.")

    st.divider()

    st.caption(
        "EV Assistant currently uses predefined questions "
        "and answers. It does not generate answers to arbitrary questions."
    )

# ==================================================
# MODEL ERROR CHECK
# ==================================================

if model_error:
    st.error(f"Unable to load prediction model: {model_error}")
    st.stop()

# ==================================================
# VEHICLE SELECTION
# ==================================================

st.markdown(
    '<div class="section-heading">🚗 1. Choose Your Vehicle</div>',
    unsafe_allow_html=True
)

vehicle_type = st.selectbox(
    "Which electric vehicle do you use?",
    list(vehicle_profiles.keys()),
    key="vehicle_category"
)

profile = vehicle_profiles[vehicle_type]

st.markdown(f"""
<div class="vehicle-banner">
    <div class="small-label">YOUR SELECTED VEHICLE</div>
    <div class="vehicle-name">{vehicle_type}</div>
</div>
""", unsafe_allow_html=True)

st.caption(
    "Suggested values are provided for your selected vehicle. "
    "You can change them according to your vehicle."
)

st.divider()

# ==================================================
# BATTERY AND VEHICLE DETAILS
# ==================================================

st.markdown(
    '<div class="section-heading">🔋 2. Your Vehicle Details</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3, gap="large")

with col1:

    with st.container(border=True):

        st.markdown("**🔋 Battery Details**")

        battery_capacity = st.number_input(
            "What is your battery capacity? (kWh)",
            min_value=float(profile["battery"][0]),
            max_value=float(profile["battery"][1]),
            value=float(profile["battery"][2]),
            step=0.5,
            key=f"{vehicle_type}_battery",
            help=(
                "Enter the energy your vehicle's battery can store. "
                "You can find this information in your vehicle specifications."
            )
        )

        battery_percentage = st.number_input(
            "How much battery charge is left? (%)",
            min_value=1.0,
            max_value=100.0,
            value=100.0,
            step=1.0,
            help="For example, enter 10 if your battery is at 10%."
        )

        battery_age = st.number_input(
            "How old is your battery? (Years)",
            min_value=0.0,
            max_value=20.0,
            value=1.0,
            step=0.5,
            help="Enter the approximate age of your vehicle's battery."
        )

        motor_efficiency = st.number_input(
            "How efficient is your motor? (%)",
            min_value=50.0,
            max_value=100.0,
            value=90.0,
            step=1.0,
            help="If you do not know this value, you can keep the suggested value."
        )

with col2:

    with st.container(border=True):

        st.markdown("**🚘 Vehicle & Travel Details**")

        motor_power = st.number_input(
            "What is your vehicle's motor power? (kW)",
            min_value=float(profile["motor"][0]),
            max_value=float(profile["motor"][1]),
            value=float(profile["motor"][2]),
            step=0.5,
            key=f"{vehicle_type}_motor",
            help="You can find this in your vehicle's specifications. Keep the suggested value if unsure."
        )

        vehicle_weight = st.number_input(
            "What is your vehicle's weight? (kg)",
            min_value=1.0,
            max_value=100000.0,
            value=float(profile["weight"][2]),
            step=10.0,
            key=f"{vehicle_type}_weight",
            help="Enter the approximate weight of your vehicle."
        )

        avg_speed = st.number_input(
            "What speed do you usually drive at? (km/h)",
            min_value=float(profile["speed"][0]),
            max_value=float(profile["speed"][1]),
            value=float(profile["speed"][2]),
            step=1.0,
            key=f"{vehicle_type}_speed",
            help="Enter your usual average driving speed."
        )

        passengers = st.number_input(
            "How many people are travelling in your vehicle?",
            min_value=int(profile["passengers"][0]),
            max_value=int(profile["passengers"][1]),
            value=int(profile["passengers"][2]),
            step=1,
            key=f"{vehicle_type}_passengers"
        )

with col3:

    with st.container(border=True):

        st.markdown("**🌍 Road & Weather Details**")

        temperature = st.number_input(
            "What is the outside temperature? (°C)",
            min_value=-10.0,
            max_value=55.0,
            value=25.0,
            step=1.0
        )

        ac_usage = st.selectbox(
            "Do you use AC or cooling?",
            ["No", "Yes"],
            help="Choose Yes if you use air conditioning or cooling while travelling."
        )

        terrain_choice = st.selectbox(
            "What type of roads do you usually travel on?",
            ["City / Flat Roads", "Hilly Roads", "Mixed Roads"]
        )

        traffic_choice = st.selectbox(
            "How busy is the traffic usually?",
            ["Light Traffic", "Moderate Traffic", "Heavy Traffic"]
        )

        driving_choice = st.selectbox(
            "How do you usually drive?",
            [
                "Energy-saving Driving",
                "Normal Driving",
                "Quick Acceleration / Sporty Driving"
            ],
            help="Choose the option that best describes your usual driving behaviour."
        )

# ==================================================
# CONVERT SIMPLE CHOICES TO MODEL VALUES
# ==================================================

ac_usage_value = 1 if ac_usage == "Yes" else 0

terrain_mapping = {
    "City / Flat Roads": 0,
    "Hilly Roads": 1,
    "Mixed Roads": 2
}

traffic_mapping = {
    "Light Traffic": 0,
    "Moderate Traffic": 1,
    "Heavy Traffic": 2
}

driving_mapping = {
    "Energy-saving Driving": 0,
    "Normal Driving": 1,
    "Quick Acceleration / Sporty Driving": 2
}

terrain = terrain_mapping[terrain_choice]
traffic = traffic_mapping[traffic_choice]
driving_style = driving_mapping[driving_choice]

st.divider()

# ==================================================
# TRAINING RANGE VALIDATION
# ==================================================

def check_training_ranges(input_data):

    if training_data is None:
        return [
            "Training dataset not found. "
            "Input range checking is unavailable."
        ]

    warnings = []

    friendly_names = {
        "battery_capacity_kWh": "Battery capacity",
        "motor_power_kW": "Motor power",
        "vehicle_weight_kg": "Vehicle weight",
        "avg_driving_speed_kmh": "Average driving speed",
        "ambient_temperature_C": "Outside temperature",
        "motor_efficiency_pct": "Motor efficiency",
        "passengers": "Number of people travelling",
        "battery_age_years": "Battery age",
        "ac_usage": "AC or cooling usage",
        "terrain_type": "Road type",
        "traffic_condition": "Traffic condition",
        "driving_style": "Driving style"
    }

    for column in input_data.columns:

        if column not in training_data.columns:
            continue

        values = pd.to_numeric(
            training_data[column],
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        minimum = values.min()
        maximum = values.max()

        entered_value = input_data.iloc[0][column]

        if entered_value < minimum or entered_value > maximum:

            warnings.append(
                f"{friendly_names.get(column, column)}: "
                f"your entered value ({entered_value}) is outside "
                f"the range used in the training data "
                f"({minimum} to {maximum})."
            )

    return warnings

# ==================================================
# PREDICTION BUTTON
# ==================================================

st.markdown(
    '<div class="section-heading">📊 3. Calculate Your EV Range</div>',
    unsafe_allow_html=True
)

st.caption(
    "Check your details above and press the button "
    "to estimate how far your EV can travel."
)

predict_clicked = st.button(
    "🔍 Calculate My EV Range",
    type="primary",
    width="stretch"
)

# ==================================================
# PREDICTION
# ==================================================

if predict_clicked:

    input_data = pd.DataFrame([{

        "battery_capacity_kWh": battery_capacity,
        "motor_power_kW": motor_power,
        "vehicle_weight_kg": vehicle_weight,
        "avg_driving_speed_kmh": avg_speed,
        "ambient_temperature_C": temperature,
        "motor_efficiency_pct": motor_efficiency,
        "passengers": passengers,
        "battery_age_years": battery_age,
        "ac_usage": ac_usage_value,
        "terrain_type": terrain,
        "traffic_condition": traffic,
        "driving_style": driving_style

    }])

    try:

        with st.spinner("Calculating your estimated driving range..."):

            warnings = check_training_ranges(input_data)

            full_range = float(model.predict(input_data)[0])

            if not pd.notna(full_range) or full_range <= 0:
                st.error("The model could not produce a valid range estimate.")
                st.stop()

            remaining_range = (
                full_range * battery_percentage / 100
            )

        # ==========================================
        # PREDICTION RESULTS
        # ==========================================

        st.divider()

        st.markdown(
            '<div class="section-heading">📊 Your Estimated Range</div>',
            unsafe_allow_html=True
        )

        result1, result2 = st.columns(2, gap="large")

        with result1:

            st.markdown(f"""
            <div class="result-banner">
                <h3>🔋 Estimated Range with Full Battery</h3>
                <div class="range-value">{full_range:.2f} km</div>
                <p>Estimated distance with 100% battery charge</p>
            </div>
            """, unsafe_allow_html=True)

        with result2:

            st.markdown(f"""
            <div class="result-banner">
                <h3>🚗 Estimated Remaining Range</h3>
                <div class="range-value">{remaining_range:.2f} km</div>
                <p>Estimated distance with {battery_percentage:.0f}% battery charge</p>
            </div>
            """, unsafe_allow_html=True)

        # ==========================================
        # SIMPLE EXPLANATION
        # ==========================================

        st.markdown(f"""
        <div class="success-card">
            Based on the details you entered, your vehicle may
            travel approximately <b>{remaining_range:.2f} km</b>
            with its current battery charge.
        </div>
        """, unsafe_allow_html=True)

        # ==========================================
        # VEHICLE SUMMARY
        # ==========================================

        st.markdown(
            '<div class="section-heading">🚘 Your Vehicle Summary</div>',
            unsafe_allow_html=True
        )

        summary1, summary2, summary3 = st.columns(3, gap="large")

        with summary1:

            st.markdown(f"""
            <div class="summary-card">
                <div class="summary-label">Your Vehicle</div>
                <div class="summary-value">{vehicle_type}</div>
            </div>
            """, unsafe_allow_html=True)

        with summary2:

            st.markdown(f"""
            <div class="summary-card">
                <div class="summary-label">Battery Capacity</div>
                <div class="summary-value">{battery_capacity:.1f} kWh</div>
            </div>
            """, unsafe_allow_html=True)

        with summary3:

            st.markdown(f"""
            <div class="summary-card">
                <div class="summary-label">Current Battery Charge</div>
                <div class="summary-value">{battery_percentage:.0f}%</div>
            </div>
            """, unsafe_allow_html=True)

        # ==========================================
        # RANGE COMPARISON
        # ==========================================

        st.markdown(
            '<div class="section-heading">📈 Compare Your Range</div>',
            unsafe_allow_html=True
        )

        with st.container(border=True):

            fig, ax = plt.subplots(figsize=(10, 4))

            labels = [
                "Full Battery Range",
                f"Current Battery Range ({battery_percentage:.0f}%)"
            ]

            values = [
                full_range,
                remaining_range
            ]

            bars = ax.barh(
                labels,
                values,
                height=0.48,
                color=["#087f5b", "#34b389"],
                edgecolor="white"
            )

            ax.set_xlabel(
                "Estimated Distance (km)",
                fontsize=11,
                fontweight="bold",
                labelpad=12
            )

            ax.set_title(
                "Your Estimated Driving Range",
                fontsize=15,
                fontweight="bold",
                pad=18
            )

            ax.set_xlim(0, max(full_range * 1.25, 1))

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(False)

            ax.grid(
                axis="x",
                linestyle="--",
                alpha=0.25
            )

            ax.set_axisbelow(True)

            ax.tick_params(
                axis="both",
                labelsize=10,
                length=0,
                pad=10
            )

            for bar in bars:

                width = bar.get_width()

                ax.text(
                    width + max(full_range * 0.015, 0.1),
                    bar.get_y() + bar.get_height() / 2,
                    f"{width:.2f} km",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="#075b42"
                )

            fig.patch.set_facecolor("white")
            ax.set_facecolor("white")

            fig.tight_layout()

            st.pyplot(fig, width="stretch")

            plt.close(fig)

        # ==========================================
        # INPUT CHECK
        # ==========================================

        st.markdown(
            '<div class="section-heading">🔎 Input Check</div>',
            unsafe_allow_html=True
        )

        if warnings:

            st.markdown("""
            <div class="warning-card">
                ⚠️ Some of your entered details are outside
                the ranges found in the training data.
                Please treat this estimate with extra caution.
            </div>
            """, unsafe_allow_html=True)

            with st.expander("See which details need attention"):

                for warning in warnings:
                    st.write("• " + warning)

        else:

            st.markdown("""
            <div class="success-card">
                ✓ Your entered details are within the ranges
                found in the training data. This does not
                guarantee that the prediction will be accurate.
            </div>
            """, unsafe_allow_html=True)

        # ==========================================
        # DISCLAIMER
        # ==========================================

        st.markdown("""
        <div class="disclaimer-card">
            ℹ️ <b>Important Information</b><br><br>
            This result is an estimate, not a guaranteed driving distance.
            The remaining range is calculated using your battery
            percentage and the full-battery range predicted by the model.
            Actual distance may change depending on traffic, road type,
            weather, battery condition and driving behaviour.
        </div>
        """, unsafe_allow_html=True)

        st.caption(
            "This research model has not been independently validated "
            "for every vehicle category."
        )

    except Exception as error:

        st.error(f"Prediction error: {error}")

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown("""
<div class="footer">
    🔋 EV Range Predictor |
    🤖 EV Assistant |
    Machine Learning Project |
    Python • Pandas • Scikit-learn • Streamlit
</div>
""", unsafe_allow_html=True)