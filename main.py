
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from io import BytesIO
from datetime import datetime
from pathlib import Path

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EV Range Predictor | EV Assistant",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "ev_range_model.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "india_ev_range_dataset.csv"

FEATURES = [
    "battery_capacity_kWh",
    "motor_power_kW",
    "vehicle_weight_kg",
    "avg_driving_speed_kmh",
    "ambient_temperature_C",
    "motor_efficiency_pct",
    "passengers",
    "battery_age_years",
    "ac_usage",
    "terrain_type",
    "traffic_condition",
    "driving_style"
]

# ============================================================
# 2. LOAD MODEL AND DATASET
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    if DATASET_PATH.exists():
        return pd.read_csv(DATASET_PATH)
    return None


try:
    model = load_model()
    model_error = None
except Exception as error:
    model = None
    model_error = str(error)

try:
    dataset = load_dataset()
except Exception:
    dataset = None

# ============================================================
# 3. VEHICLE PROFILES
# ============================================================

VEHICLE_PROFILES = {
    "Electric Scooter": {
        "battery": 3.5, "motor": 2.5, "weight": 110,
        "speed": 35, "passengers": 1, "icon": "🛵",
        "description": "Compact electric two-wheeler"
    },
    "Electric Motorcycle": {
        "battery": 5.0, "motor": 5.0, "weight": 150,
        "speed": 50, "passengers": 1, "icon": "🏍️",
        "description": "Electric performance two-wheeler"
    },
    "Electric Car": {
        "battery": 40.0, "motor": 100.0, "weight": 1500,
        "speed": 60, "passengers": 2, "icon": "🚗",
        "description": "Personal electric vehicle"
    },
    "Electric Van": {
        "battery": 60.0, "motor": 120.0, "weight": 2200,
        "speed": 50, "passengers": 3, "icon": "🚐",
        "description": "Electric passenger or cargo van"
    },
    "Electric Bus": {
        "battery": 150.0, "motor": 200.0, "weight": 9000,
        "speed": 40, "passengers": 30, "icon": "🚌",
        "description": "Electric public transport vehicle"
    }
}

if "selected_vehicle" not in st.session_state:
    st.session_state.selected_vehicle = "Electric Scooter"

# ============================================================
# 4. EV ASSISTANT KNOWLEDGE BASE
# ============================================================

EV_ANSWERS = {
    "What is an EV?":
        "An Electric Vehicle (EV) uses an electric motor and a battery instead of a conventional petrol or diesel engine.",

    "How does an EV work?":
        "An EV stores electrical energy in its battery. The battery supplies power to an electric motor, which drives the wheels.",

    "How do I charge an EV?":
        "Connect your vehicle to a compatible charging point. Charging time depends on battery capacity, charger power, and the vehicle's charging system.",

    "What is EV range?":
        "EV range is the estimated distance a vehicle can travel using its available battery energy.",

    "What is regenerative braking?":
        "Regenerative braking recovers some energy during deceleration and sends it back to the battery.",

    "What is the difference between kW and kWh?":
        "kW measures power, while kWh measures energy. Battery capacity is usually expressed in kWh, and motor power in kW.",

    "Why can EV range change?":
        "Range can change because of speed, temperature, traffic, road conditions, vehicle weight, AC usage, and driving style.",

    "Battery capacity (kWh)":
        "Battery capacity represents the amount of energy the battery can store. It is measured in kilowatt-hours (kWh).",

    "Battery charge left (%)":
        "This is the percentage of battery energy currently available. For example, 50% means approximately half of the usable battery charge remains.",

    "Battery age (years)":
        "Battery age can affect battery health and available energy. Older batteries may have reduced usable capacity.",

    "Motor efficiency (%)":
        "Motor efficiency indicates how effectively electrical energy is converted into mechanical output.",

    "Motor power (kW)":
        "Motor power describes the rate at which the motor can deliver energy. It is measured in kilowatts (kW).",

    "Vehicle weight (kg)":
        "Vehicle weight affects the energy needed to move the vehicle. Additional load can increase energy consumption.",

    "Driving speed (km/h)":
        "Average driving speed affects energy consumption. Higher speeds can increase air resistance and reduce range.",

    "Outside temperature":
        "Very hot or cold conditions can affect battery performance and energy consumption.",

    "AC or cooling":
        "Using air conditioning consumes additional electrical energy and may reduce the available driving range.",

    "Road type":
        "Hilly roads generally require more energy during climbs. Flat roads may require less energy under similar conditions.",

    "Traffic and driving style":
        "Frequent acceleration, braking, and stop-and-go traffic can affect energy consumption. Smooth driving may help improve efficiency.",

    "How accurate is this prediction?":
        "The result is an estimate produced by your trained machine-learning model. Actual range can differ depending on real driving conditions.",

    "How do I use the predictor?":
        "Choose a vehicle category, enter its specifications and driving conditions, set the remaining battery percentage, and select Predict EV Range.",

    # ---- Additional EV Assistant topics (quick questions) ----
    "Battery lifespan and degradation":
        "EV batteries lose capacity slowly over time, a process called degradation. Most modern lithium-ion packs keep roughly 70-80% of their original capacity after 8-10 years or around 1,00,000-1,60,000 km, and many manufacturers offer a warranty covering this. Degradation is faster with frequent fast charging, regularly charging to 100% or draining to 0%, and prolonged exposure to high heat. Keeping the charge between about 20% and 80% for daily use helps extend battery life. A degraded battery means lower usable capacity, so the predicted range will also be lower.",

    "Battery charging time":
        "Charging time depends on battery capacity, charger power, and the vehicle's maximum charging rate. As a rough guide: charging time (hours) = battery capacity (kWh) / charger power (kW), plus some loss. A standard home socket (about 2-3 kW) can take several hours for a scooter or overnight for a car. A home or office AC wall charger (about 3-7 kW) typically needs 6-10 hours for a car battery. DC fast chargers can add 10% to 80% in roughly 30-60 minutes, but charging slows down above about 80% to protect the battery.",

    "Regenerative braking":
        "Regenerative braking turns the motor into a generator when you lift off the accelerator or press the brake. Instead of wasting the vehicle's motion as heat in the brake pads, it converts part of it back into electricity and sends it to the battery. It is most useful in stop-and-go traffic and when going downhill, and it also reduces brake pad wear. It does not recover all the energy used, and it works less effectively when the battery is full or very cold.",

    "AC impact on EV range":
        "Air conditioning and heating draw power from the same battery that drives the vehicle. In hot weather the AC compressor can reduce range by roughly 5-15%, depending on the temperature, vehicle size, and how long the AC runs. The effect is larger in slow traffic because the vehicle spends more time using energy for cooling without covering much distance. To limit the loss, pre-cool the cabin while the vehicle is still plugged in, use a moderate temperature setting, and use the eco climate mode if available.",

    "Driving speed and range":
        "Range usually falls as speed increases because air resistance grows rapidly with speed (roughly with the square of speed). Very low speeds are not always the most efficient either, because auxiliary loads like lights and AC keep using energy. Most EVs are most efficient at moderate, steady speeds, often around 40-60 km/h. Highway speeds can noticeably reduce range compared with city driving. Smooth, steady driving with gentle acceleration helps you get closer to the predicted range.",

    "Tyre pressure and range":
        "Under-inflated tyres have more rolling resistance, so the motor must use more energy to move the vehicle and range drops. Low pressure also increases tyre wear and can affect handling and safety. Check pressure regularly (at least monthly, and before long trips) when the tyres are cold, and follow the pressure recommended by the manufacturer, which is usually shown on a sticker in the door frame or in the owner's manual. Proper inflation can help recover some lost range.",

    "EV maintenance":
        "EVs need less routine maintenance than petrol or diesel vehicles because they have no engine oil, spark plugs, exhaust, or clutch. Items that still need regular attention include tyres (pressure, rotation, and wear), brakes (brake pads last longer thanks to regenerative braking, but brake fluid should be checked), coolant for the battery and power electronics, the 12V auxiliary battery, cabin air filter, wipers, suspension, and software updates. Follow the manufacturer's service schedule and have the battery health checked periodically.",

    "Battery temperature":
        "Batteries work best within a moderate temperature window, typically around 15-35 degrees C. In cold conditions the battery's chemical reactions slow down, so usable capacity and charging speed drop and range is reduced. In very hot conditions, the battery management system may limit power and charging speed to protect the cells, and constant high heat accelerates degradation. Many EVs have thermal management systems (liquid cooling or heating) to keep the pack in a safe range. Parking in shade and avoiding fast charging right after hard driving in extreme heat can help.",

    "Charging cost":
        "Charging cost = energy added (kWh) x electricity price per kWh, with some additional energy lost during charging. For example, adding 30 kWh at a price of Rs. 8 per kWh would cost about Rs. 240. Home charging is usually cheapest, while public and fast chargers generally cost more per kWh. Tariffs differ by state, electricity provider, time of day, and charging network, so check your local rate. Cost per km is typically much lower than for a petrol vehicle.",

    "EV vs petrol vehicles":
        "EVs are generally more energy-efficient than petrol vehicles because electric motors convert a much larger share of energy into motion. EVs usually have lower running costs, fewer moving parts, lower maintenance needs, instant torque, quiet operation, and no tailpipe emissions. Petrol vehicles usually have a lower purchase price, faster refuelling, and easier refuelling access, while EVs depend on charging infrastructure and can have a limited range on long trips. The best choice depends on your daily distance, access to charging, budget, and usage pattern.",

    "Motor efficiency":
        "Motor efficiency describes how much of the electrical energy taken from the battery is converted into useful mechanical power at the wheels, with the rest lost as heat. Modern EV motors often reach about 85-95% efficiency under good operating conditions, which is much higher than a typical petrol engine. A more efficient motor uses less battery energy for the same distance, which increases range. Efficiency varies with speed and load, so it is not constant, and losses in the controller, gearbox, and wiring also matter.",

    "Traffic and terrain impact":
        "Both traffic and terrain change how much energy a trip uses. Stop-and-go traffic means frequent acceleration, which uses a lot of energy, although regenerative braking recovers part of it, and AC or accessories keep drawing power while the vehicle moves slowly. Hilly terrain increases energy use on climbs because the motor must work against gravity, while descents can return some energy through regeneration. Flat roads with smooth, steady traffic are usually the most efficient, so range on hilly or congested routes is typically lower than on flat, free-flowing roads."
}

# Topics added for the extra EV Assistant questions. Each topic lists
# specific phrases; the topic with the strongest phrase match wins.
# Generic single words (such as just "speed" or "battery") are left to
# the original keyword rules in find_answer().
EXTRA_TOPIC_PHRASES = [
    ("Battery lifespan and degradation", [
        "lifespan", "life span", "degrad", "battery life", "battery health",
        "battery last", "last longer", "how long does the battery",
        "battery wear", "battery warranty", "capacity loss", "state of health"
    ]),
    ("Battery charging time", [
        "charging time", "charge time", "time to charge", "take to charge",
        "long to charge", "long does it take to charge", "fast charging",
        "fast charger", "full charge", "hours to charge", "charging duration",
        "charging speed", "how long to charge", "charging take"
    ]),
    ("Regenerative braking", [
        "regenerative", "regen", "one pedal", "one-pedal", "braking",
        "recover energy", "energy recovery", "brake energy"
    ]),
    ("AC impact on EV range", [
        "air conditioning", "air-conditioning", "air conditioner",
        "ac impact", "ac usage", "ac affect", "ac on", "aircon", "a/c",
        "climate control", "heater", "heating", "cabin cooling", "ac and range",
        "use of ac", "using ac", "with ac", "ac drain"
    ]),
    ("Driving speed and range", [
        "speed and range", "high speed", "higher speed", "highway",
        "top speed", "driving faster", "drive faster", "speed affect",
        "speed impact", "speed effect", "speed reduce", "speed on range",
        "fast driving", "km/h and range", "vehicle speed"
    ]),
    ("Tyre pressure and range", [
        "tyre", "tire", "tyres", "tires", "pressure", "inflat",
        "rolling resistance", "air pressure"
    ]),
    ("EV maintenance", [
        "maintenance", "maintain", "servicing", "service cost", "service schedule",
        "upkeep", "brake pad", "oil change", "repair", "regular service",
        "look after", "take care"
    ]),
    ("Battery temperature", [
        "battery temperature", "battery temp", "battery heat", "overheat",
        "thermal", "battery cooling", "battery cold", "battery hot",
        "cold weather", "hot weather", "heat affect", "cold affect",
        "temperature of the battery", "temperature affect", "temperature impact",
        "winter", "summer"
    ]),
    ("Charging cost", [
        "charging cost", "cost of charging", "cost to charge", "charging price",
        "charging fee", "charging charges", "electricity cost", "electricity bill",
        "electricity price", "price per unit", "per unit", "per kwh", "tariff",
        "cost per km", "running cost", "how much does it cost", "how much to charge",
        "cost of electricity", "charge cost", "cost of ev charging"
    ]),
    ("EV vs petrol vehicles", [
        "petrol", "diesel", "gasoline", "ice vehicle", "fuel car",
        "fuel vehicle", "ev vs", "vs ev", "electric vs", "versus",
        "better than", "compared to", "compare with", "combustion",
        "conventional vehicle", "conventional car"
    ]),
    ("Motor efficiency", [
        "motor efficiency", "motor efficient", "efficient motor",
        "motor losses", "motor loss", "motor performance", "efficiency of the motor",
        "efficiency of motor", "how efficient"
    ]),
    ("Traffic and terrain impact", [
        "traffic and terrain", "terrain", "hilly", "uphill", "downhill",
        "slope", "congestion", "stop and go", "stop-and-go", "traffic jam",
        "traffic impact", "traffic affect", "traffic effect", "road condition",
        "heavy traffic", "hills", "gradient"
    ]),
]


def find_answer(question):
    if question in EV_ANSWERS:
        return EV_ANSWERS[question]

    query = question.lower().strip()

    # Typed questions: try the new, more specific topics first.
    import re as _re
    best_key = None
    best_score = 0
    for topic_key, phrases in EXTRA_TOPIC_PHRASES:
        score = sum(len(p) for p in phrases if p in query)
        # "AC" is matched as a whole word so it is not found inside
        # words such as "accuracy" or "capacity".
        if topic_key == "AC impact on EV range" and _re.search(r"\bac\b", query):
            score += 6
        if score > best_score:
            best_key = topic_key
            best_score = score
    if best_key:
        return EV_ANSWERS[best_key]

    keywords = {
        ("battery", "charge", "capacity", "kwh"): "Battery capacity (kWh)",
        ("range", "distance"): "What is EV range?",
        ("charging", "charger"): "How do I charge an EV?",
        ("temperature", "weather", "cold", "hot"): "Outside temperature",
        ("motor", "efficiency", "power"): "Motor efficiency (%)",
        ("speed", "fast"): "Driving speed (km/h)",
        ("weight", "load", "passenger"): "Vehicle weight (kg)",
        ("traffic", "driving", "acceleration"): "Traffic and driving style",
        ("hill", "road", "terrain"): "Road type",
        ("air conditioning", "ac", "cooling"): "AC or cooling",
        ("accuracy", "accurate", "reliable"): "How accurate is this prediction?",
        ("predictor", "use", "calculate"): "How do I use the predictor?"
    }

    for words, answer_key in keywords.items():
        if any(
            _re.search(r"\bac\b", query) if word == "ac" else word in query
            for word in words
        ):
            return EV_ANSWERS[answer_key]

    return (
        "I can help with EV range, battery capacity, charging, "
        "motor efficiency, driving conditions, and using this "
        "predictor. Try one of the suggested questions."
    )

# ============================================================
# 5. SESSION STATE
# ============================================================

if "assistant_messages" not in st.session_state:
    st.session_state.assistant_messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! I'm EV Assistant. Ask me about electric "
                "vehicles or how to use the range predictor."
            )
        }
    ]

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ============================================================
# 6. CUSTOM CSS - HIGH CONTRAST AND READABILITY
# ============================================================

st.markdown("""
<style>

/* GLOBAL APPLICATION */

.stApp {
    background-color: #F7FAF8 !important;
    color: #17251E !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* MAIN HEADING */

.main-heading {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1.4px;
    color: #153C2A !important;
    margin-bottom: 4px;
}

.main-subtitle {
    color: #294B37 !important;
    font-size: 15px;
    line-height: 1.7 !important;
    margin-bottom: 25px;
}

/* HERO BANNER */

.hero{
    position:relative;
    overflow:hidden;
    border-radius:28px;
    padding:40px;
    background:
    linear-gradient(135deg,#0F172A 0%,#166534 50%,#22C55E 100%);
    color:white;
    box-shadow:0 20px 50px rgba(0,0,0,.25);
}

.hero::before{
    content:"";
    position:absolute;
    width:400px;
    height:400px;
    border-radius:50%;
    background:rgba(255,255,255,.08);
    top:-150px;
    right:-100px;
}

.hero::after{
    content:"⚡";
    position:absolute;
    right:40px;
    top:20px;
    font-size:120px;
    opacity:.12;
}

.hero-title{
    font-size:42px;
    font-weight:900;
    color:white;
    margin-bottom:12px;
}

.hero-text{
    font-size:18px;
    line-height:1.7;
    max-width:700px;
    opacity:.95;
}

/* SECTION TITLES */

.section-title {
    color: #173D2A !important;
    font-size: 21px;
    font-weight: 750;
    margin-top: 18px;
    margin-bottom: 13px;
}

/* VEHICLE BUTTONS */

div[class*="st-key-vehicle_logo_"] {
    margin-bottom: 3px;
}

div[class*="st-key-vehicle_logo_"] button {
    width: 100% !important;
    min-height: 66px !important;
    height: 66px !important;
    padding: 4px !important;
    border-radius: 13px !important;
    font-size: 25px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease;
}

div[class*="st-key-vehicle_logo_"] button[kind="secondary"] {
    background: #FFFFFF !important;
    color: #24563B !important;
    border: 1px solid #DCE9E0 !important;
}

div[class*="st-key-vehicle_logo_"] button[kind="primary"] {
    background: #1D7549 !important;
    color: #FFFFFF !important;
    border: 2px solid #1D7549 !important;
    box-shadow: 0 3px 12px rgba(29, 117, 73, 0.18);
}

/* Larger vehicle logos (icon inside the Streamlit button label) */
div[class*="st-key-vehicle_logo_"] button {
    min-height: 88px !important;
    height: 88px !important;
}

div[class*="st-key-vehicle_logo_"] button p,
div[class*="st-key-vehicle_logo_"] button div[data-testid="stMarkdownContainer"] {
    font-size: 46px !important;
    line-height: 1 !important;
    margin: 0 !important;
}

.vehicle-name {
    text-align: center;
    color: #244C35 !important;
    font-size: 11px;
    font-weight: 700;
    line-height: 1.5 !important;
    margin-top: 5px;
    margin-bottom: 8px;
}

/* STREAMLIT WIDGET LABELS */

div[data-testid="stWidgetLabel"],
label[data-testid="stWidgetLabel"] {
    display: block !important;
    width: 100% !important;
    height: auto !important;
    min-height: 0 !important;
    overflow: visible !important;
    opacity: 1 !important;
    margin-bottom: 7px !important;
}

div[data-testid="stWidgetLabel"] *,
label[data-testid="stWidgetLabel"] * {
    color: #153C2A !important;
    -webkit-text-fill-color: #153C2A !important;
    opacity: 1 !important;
    font-size: 15px !important;
    font-weight: 750 !important;
    line-height: 1.65 !important;
    text-shadow: none !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    overflow-wrap: break-word !important;
}

.stNumberInput label,
.stSelectbox label,
.stSlider label,
.stTextInput label {
    color: #153C2A !important;
    opacity: 1 !important;
    font-weight: 750 !important;
}

/* INPUT FIELDS */

div[data-baseweb="input"] {
    background: #FFFFFF !important;
    border: 1px solid #B9CCBF !important;
    border-radius: 9px !important;
}

div[data-baseweb="input"] input {
    color: #173D2A !important;
    background-color: #FFFFFF !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    -webkit-text-fill-color: #173D2A !important;
    opacity: 1 !important;
}

/* NUMBER INPUT */

div[data-testid="stNumberInput"] button {
    color: #173D2A !important;
    background: #EDF4EF !important;
}

/* SELECTBOX */

div[data-baseweb="select"] {
    background-color: #FFFFFF !important;
    border: 1px solid #B9CCBF !important;
    border-radius: 9px !important;
}

div[data-baseweb="select"] * {
    color: #173D2A !important;
    -webkit-text-fill-color: #173D2A !important;
    font-size: 14px !important;
    opacity: 1 !important;
}

/* DROPDOWN MENU OPTIONS */

div[data-baseweb="popover"] {
    background: #FFFFFF !important;
}

div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] li {
    background: #FFFFFF !important;
    color: #173D2A !important;
    opacity: 1 !important;
}

div[data-baseweb="popover"] li * {
    color: #173D2A !important;
    -webkit-text-fill-color: #173D2A !important;
    font-size: 14px !important;
}

/* SLIDER */

div[data-testid="stSlider"] * {
    color: #173D2A !important;
}

div[data-testid="stSlider"] p {
    font-weight: 750 !important;
    line-height: 1.6 !important;
}

div[data-testid="stSlider"] [data-testid="stTickBarMin"],
div[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: #294B37 !important;
}

/* GENERAL TEXT */

.stMarkdown p,
div[data-testid="stCaptionContainer"] p {
    color: #294B37 !important;
    line-height: 1.7 !important;
    overflow-wrap: break-word !important;
}

.stCaption,
small {
    color: #405B49 !important;
}

/* MAIN BUTTONS */

.stFormSubmitButton > button {
    background: #1D7549 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    min-height: 48px;
    font-weight: 700 !important;
    font-size: 15px !important;
}

.stFormSubmitButton > button p {
    color: #FFFFFF !important;
}

.stFormSubmitButton > button:hover {
    background: #155B38 !important;
    color: #FFFFFF !important;
}

/* RESULT CARDS */

.result-card{
    background:rgba(255,255,255,.9);
    backdrop-filter:blur(14px);
    border-radius:20px;
    padding:25px;
    border:1px solid rgba(255,255,255,.4);

    box-shadow:
    0 10px 30px rgba(0,0,0,.08);

    transition:.3s;
}

.result-card:hover{
    transform:translateY(-8px);
    box-shadow:
    0 20px 40px rgba(0,0,0,.12);
}


/* INFORMATION CARDS */

.info-card {
    background: #FFFFFF;
    border: 1px solid #E4EEE7;
    padding: 18px;
    border-radius: 13px;
    margin-bottom: 12px;
    color: #294A37 !important;
    line-height: 1.8 !important;
    overflow-wrap: anywhere !important;
}

.info-card strong {
    color: #183D2A !important;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #405B49 !important;
    font-size: 12px;
    line-height: 1.7 !important;
    padding: 25px 0 5px 0;
}

/* FLOATING CHATBOT - DESKTOP */

.st-key-assistant_launcher {
    position: fixed;
    right: 25px;
    bottom: 110px;
    z-index: 99999;
    width: 64px;
}

.st-key-assistant_launcher button {
    width: 58px;
    height: 58px;
    min-height: 58px;
    border-radius: 50%;
    background: #176B42 !important;
    color: #FFFFFF !important;
    border: 3px solid #FFFFFF !important;
    box-shadow: 0 5px 22px rgba(0, 0, 0, 0.20);
    font-size: 25px;
    padding: 0;
}

.st-key-assistant_launcher button:hover {
    background: #104F30 !important;
    color: #FFFFFF !important;
    transform: translateY(-2px);
}

/* CHATBOT DIALOG */

div[data-testid="stDialog"] {
    z-index: 100000;
}

div[data-testid="stDialog"] > div {
    border-radius: 18px;
    border: 1px solid #E2EEE6;
    box-shadow: 0 12px 45px rgba(0, 0, 0, 0.17);
}

div[data-testid="stDialog"] h2 {
    color: #17452E !important;
    font-weight: 750;
}

/* CHAT CAPTION */

.chat-caption {
    font-size: 13px;
    color: #294B37 !important;
    line-height: 1.7 !important;
    margin: 3px 0 12px 0;
}

/* CHAT MESSAGES */

div[data-testid="stChatMessage"] {
    border-radius: 13px;
    padding: 12px;
    margin-bottom: 10px;
}

div[data-testid="stChatMessage"] p {
    color: #243D2E !important;
    -webkit-text-fill-color: #243D2E !important;
    font-size: 14px !important;
    line-height: 1.8 !important;
    overflow-wrap: anywhere !important;
}

/* CHATBOT QUICK QUESTIONS */

div[data-testid="stDialog"] .stButton {
    width: 100% !important;
}

div[data-testid="stDialog"] .stButton button {
    background: #F1F7F3 !important;
    color: #173D2A !important;
    border: 1px solid #D5E6DA !important;
    border-radius: 10px !important;
    width: 100% !important;
    min-height: 52px !important;
    height: auto !important;
    padding: 12px 15px !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    overflow-wrap: anywhere !important;
    text-align: left !important;
    line-height: 1.6 !important;
    font-size: 14px !important;
    font-weight: 700 !important;
}

div[data-testid="stDialog"] .stButton button p {
    color: #173D2A !important;
    -webkit-text-fill-color: #173D2A !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    overflow-wrap: anywhere !important;
    text-align: left !important;
    line-height: 1.6 !important;
    margin: 0 !important;
}

div[data-testid="stDialog"] .stButton button:hover {
    background: #E1F0E6 !important;
    color: #17452E !important;
}

/* CHAT INPUT */

div[data-testid="stDialog"] input {
    color: #173D2A !important;
    background: #FFFFFF !important;
    font-size: 14px !important;
    -webkit-text-fill-color: #173D2A !important;
}

/* MOBILE LAYOUT */

@media (max-width: 700px) {

    .main-heading {
        font-size: 29px;
    }

    .main-subtitle {
        font-size: 14px;
    }

    .hero {
        padding: 20px;
    }

    .hero-title {
        font-size: 21px;
    }

    .hero-text {
        font-size: 14px;
    }

    /* MOBILE CHATBOT POSITION */

    .st-key-assistant_launcher {
        right: 14px;
        bottom: 100px;
    }

    div[class*="st-key-vehicle_logo_"] button {
        min-height: 55px !important;
        height: 55px !important;
        font-size: 21px !important;
    }

    div[class*="st-key-vehicle_logo_"] button {
        min-height: 68px !important;
        height: 68px !important;
    }

    div[class*="st-key-vehicle_logo_"] button p,
    div[class*="st-key-vehicle_logo_"] button div[data-testid="stMarkdownContainer"] {
        font-size: 34px !important;
    }

    .vehicle-name {
        font-size: 9px;
    }

    div[data-testid="stWidgetLabel"] *,
    label[data-testid="stWidgetLabel"] * {
        font-size: 14px !important;
    }

    div[data-testid="stDialog"] .stButton button {
        font-size: 13px !important;
        padding: 10px 9px !important;
    }
}


/* PREMIUM DASHBOARD ENHANCEMENTS */
.stApp {
    background:
        radial-gradient(circle at 8% 0%, rgba(31, 132, 84, 0.08), transparent 28%),
        #F5F8F6 !important;
}
.block-container { max-width: 1320px; }
.hero {
    background: linear-gradient(115deg, #102F24 0%, #176B42 58%, #25A36A 100%);
    box-shadow: 0 12px 30px rgba(19, 83, 52, 0.14);
    position: relative;
    overflow: hidden;
}
.hero:after {
    content: "⚡";
    position: absolute;
    right: 34px;
    top: 8px;
    font-size: 76px;
    opacity: 0.14;
}
.result-card {
    border: 1px solid #DCEAE1;
    box-shadow: 0 8px 24px rgba(19, 67, 43, 0.07);
    transition: transform .18s ease, box-shadow .18s ease;
}
.result-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 28px rgba(19, 67, 43, 0.12);
}
.stButton > button, .stDownloadButton > button {
    border-radius: 10px !important;
    font-weight: 700 !important;
}
div[data-testid="stTabs"] button {
    font-weight: 700 !important;
}
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E1ECE5;
    border-radius: 13px;
    padding: 13px;
}
div[data-testid="stMetric"] label { color: #315642 !important; }
div[data-testid="stMetricValue"] { color: #176B42 !important; }

/* DASHBOARD OVERVIEW - VISUAL ONLY */
.dashboard-overview-title {
    color: #315642;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin: 4px 0 10px 2px;
}
.dashboard-overview {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin: 0 0 28px 0;
}
.dashboard-overview-card {
    background: linear-gradient(145deg, #FFFFFF, #F0F7F2);
    border: 1px solid #DCEAE1;
    border-radius: 15px;
    padding: 17px 18px;
    box-shadow: 0 7px 20px rgba(19, 67, 43, 0.055);
    transition: transform .18s ease, box-shadow .18s ease;
}
.dashboard-overview-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 25px rgba(19, 67, 43, 0.10);
}
.dashboard-overview-icon {
    font-size: 21px;
    margin-bottom: 8px;
}
.dashboard-overview-value {
    color: #176B42;
    font-size: 24px;
    line-height: 1.15;
    font-weight: 850;
}
.dashboard-overview-label {
    color: #315642;
    font-size: 12px;
    font-weight: 650;
    margin-top: 5px;
}
.section-title {
    border-left: 4px solid #25A36A;
    padding-left: 11px;
}
.info-card {
    box-shadow: 0 7px 20px rgba(19, 67, 43, 0.045);
    transition: transform .18s ease;
}
.info-card:hover { transform: translateY(-2px); }

@media (max-width: 700px) {
    .dashboard-overview { grid-template-columns: 1fr; gap: 9px; }
    .dashboard-overview-card { padding: 13px 15px; }
    .dashboard-overview-value { font-size: 21px; }
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# LIGHT, READABLE MAIN-PAGE CONTROLS
# Works in both light and dark browser modes. Only the main page is
# styled; the chatbot dialog, vehicle logos and launcher are untouched.
# ============================================================

st.markdown("""
<style>
:root { color-scheme: light; }

/* Top bar */
header[data-testid="stHeader"] {
    background: transparent !important;
}
/* Hide the local-only Deploy button */
div[data-testid="stAppDeployButton"],
.stDeployButton,
[data-testid="stToolbar"] .stAppDeployButton {
    display: none !important;
}
/* Slim green accent line across the top of the page */
.stApp::before {
    content: "";
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 4px;
    background: linear-gradient(90deg, #102F24, #176B42, #25A36A);
    z-index: 1000;
}
header[data-testid="stHeader"] * {
    color: #24563B !important;
}

/* Action buttons: Predict, Compare, Download, Clear */
:where([data-testid="stMain"], section.main)
:where(div[data-testid="stButton"], div[data-testid="stDownloadButton"]) button {
    background: #176B42 !important;
    color: #FFFFFF !important;
    border: 1px solid #176B42 !important;
    font-weight: 650 !important;
    box-shadow: 0 3px 10px rgba(23, 107, 66, 0.16);
    transition: background .18s ease, transform .18s ease;
}
:where([data-testid="stMain"], section.main)
:where(div[data-testid="stButton"], div[data-testid="stDownloadButton"]) button:hover {
    background: #104F30 !important;
    border-color: #104F30 !important;
    transform: translateY(-1px);
}
:where([data-testid="stMain"], section.main)
:where(div[data-testid="stButton"], div[data-testid="stDownloadButton"]) button p {
    color: inherit !important;
}

/* Inputs and dropdowns */
:where([data-testid="stMain"], section.main) [data-baseweb="select"] > div,
:where([data-testid="stMain"], section.main) [data-baseweb="input"],
:where([data-testid="stMain"], section.main) [data-baseweb="base-input"] {
    background: #FFFFFF !important;
    border-color: #DCE9E0 !important;
}
:where([data-testid="stMain"], section.main) [data-baseweb="select"] * ,
:where([data-testid="stMain"], section.main) [data-baseweb="base-input"] input {
    color: #244C35 !important;
    -webkit-text-fill-color: #244C35 !important;
}
:where([data-testid="stMain"], section.main) [data-baseweb="select"] svg {
    fill: #24563B !important;
}
:where([data-testid="stMain"], section.main) [data-testid="stNumberInput"] button {
    background: #EAF3EE !important;
    color: #24563B !important;
    border: none !important;
}

/* Recent predictions table */
.ev-history-wrap {
    overflow-x: auto;
    border: 1px solid #DCEAE1;
    border-radius: 14px;
    box-shadow: 0 8px 24px rgba(19, 67, 43, 0.07);
    margin-bottom: 14px;
    background: #FFFFFF;
}
.ev-history-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
}
.ev-history-table th {
    background: #176B42;
    color: #FFFFFF !important;
    text-align: left;
    font-weight: 650;
    padding: 11px 14px;
    white-space: nowrap;
}
.ev-history-table td {
    color: #244C35 !important;
    padding: 10px 14px;
    border-top: 1px solid #E6F0EA;
    background: #FFFFFF;
    white-space: nowrap;
}
.ev-history-table tbody tr:nth-child(even) td { background: #F3F8F5; }

/* Page title and subtitle */
.main-heading {
    font-size: 46px;
    font-weight: 850;
    letter-spacing: -1.8px;
    line-height: 1.1;
    background: linear-gradient(90deg, #0F3D2A 0%, #176B42 55%, #25A36A 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    color: transparent !important;
    width: fit-content;
    max-width: 100%;
    margin-bottom: 8px;
}
.main-subtitle {
    color: #3C5A49 !important;
    font-size: 16.5px;
    margin-bottom: 28px;
}

/* Green banner */
.hero {
    background:
        radial-gradient(circle at 88% 15%, rgba(255, 255, 255, 0.16), transparent 38%),
        linear-gradient(115deg, #0F2E23 0%, #176B42 58%, #25A36A 100%);
    border-radius: 22px;
    padding: 32px 36px;
    box-shadow: 0 16px 38px rgba(19, 83, 52, 0.20);
}
.hero-title { font-size: 31px; letter-spacing: -0.6px; margin-bottom: 8px; }
.hero-text { font-size: 16px; max-width: 760px; opacity: 0.95; }
.hero-chips { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 18px; }
.hero-chips span {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.26);
    color: #FFFFFF !important;
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 12.5px;
    font-weight: 650;
}

/* Dashboard overview cards */
.dashboard-overview-title { color: #3C5A49; letter-spacing: 2px; }
.dashboard-overview-card {
    border-left: 4px solid #25A36A;
    padding: 18px 20px;
}
.dashboard-overview-icon {
    width: 42px;
    height: 42px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 12px;
    background: #E3F1E8;
    font-size: 21px;
    margin-bottom: 13px;
}
.dashboard-overview-value { font-size: 30px; }
.dashboard-overview-label { color: #4A6657; font-size: 12.5px; }

@media (max-width: 700px) {
    .main-heading { font-size: 32px; letter-spacing: -1.2px; }
    .main-subtitle { font-size: 14.5px; }
    .hero { padding: 22px 20px; border-radius: 18px; }
    .hero-title { font-size: 23px; }
    .hero-text { font-size: 14px; }
    .hero-chips span { font-size: 11.5px; padding: 5px 11px; }
    .dashboard-overview-value { font-size: 24px; }
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 7. EV ASSISTANT CHAT WINDOW
# ============================================================

def _append_assistant_message(question):
    """Add a quick-question exchange before the dialog reruns."""
    st.session_state.assistant_messages.append({
        "role": "user",
        "content": question
    })
    st.session_state.assistant_messages.append({
        "role": "assistant",
        "content": find_answer(question)
    })


def _submit_assistant_message():
    """Process the chat input in a callback so the dialog stays open."""
    question = st.session_state.get("assistant_input", "").strip()
    if question:
        _append_assistant_message(question)


def _clear_assistant_chat():
    st.session_state.assistant_messages = [{
        "role": "assistant",
        "content": (
            "Chat cleared. What would you like to know "
            "about electric vehicles?"
        )
    }]


@st.dialog("⚡ EV Assistant", width="small")
def show_assistant():

    st.markdown(
        '<div class="chat-caption">● Online · EV knowledge assistant</div>',
        unsafe_allow_html=True
    )

    # Show the conversation first; the question box is placed at the
    # bottom of the chat panel so it is ready for the next message.
    for message in st.session_state.assistant_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    st.markdown("**Quick questions**")

    quick_questions = [
        "What is EV range?",
        "Battery capacity (kWh)",
        "How do I charge an EV?",
        "Why can EV range change?",
        "Battery lifespan and degradation",
        "Battery charging time",
        "Regenerative braking",
        "AC impact on EV range",
        "Driving speed and range",
        "Tyre pressure and range",
        "EV maintenance",
        "Battery temperature",
        "Charging cost",
        "EV vs petrol vehicles",
        "Motor efficiency",
        "Traffic and terrain impact"
    ]

    for index, question in enumerate(quick_questions):
        st.button(
            question,
            key=f"quick_question_{index}",
            use_container_width=True,
            on_click=_append_assistant_message,
            args=(question,)
        )

    st.markdown("---")

    # Keep the message composer at the bottom of the chatbot panel.
    # Callback behavior is unchanged, so the dialog stays open on send.
    with st.form("assistant_chat_form", clear_on_submit=True):
        st.text_input(
            "Your message",
            placeholder="Ask about electric vehicles...",
            key="assistant_input"
        )
        st.form_submit_button(
            "Send message",
            use_container_width=True,
            on_click=_submit_assistant_message
        )

    col_a, col_b = st.columns(2)

    with col_a:
        st.button(
            "Clear chat",
            use_container_width=True,
            on_click=_clear_assistant_chat
        )

    with col_b:
        if st.button("Close", use_container_width=True):
            st.rerun()

# ============================================================
# 8. FLOATING CHATBOT BUTTON
# ============================================================

with st.container(key="assistant_launcher"):
    if st.button(
        "⚡",
        key="open_assistant",
        help="Open EV Assistant"
    ):
        show_assistant()

# ============================================================
# 9. MAIN PAGE HEADER
# ============================================================

st.markdown(
    '<div class="main-heading">EV Range Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-subtitle">'
    'Estimate electric vehicle range using machine learning'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="hero">
    <div class="hero-title">🔋 Understand your EV range.</div>
    <div class="hero-text">
        Enter your vehicle specifications and driving conditions
        to estimate your electric vehicle's driving range.
    </div>
    <div class="hero-chips">
        <span>🤖 Machine-learning prediction</span>
        <span>🚘 5 vehicle types</span>
        <span>📄 PDF report</span>
    </div>
</div>
""", unsafe_allow_html=True)

def _dashboard_html():
    """Dashboard overview cards; the last card is live (session predictions)."""
    _history = st.session_state.get("prediction_history", [])
    _count = len(_history)
    if _count:
        try:
            _latest = f'{float(_history[0]["Available range (km)"]):.0f} km'
        except Exception:
            _latest = "\u2014"
        _live_label = f"Latest range \u00b7 {_count} prediction{'s' if _count != 1 else ''} this session"
    else:
        _latest = "\u2014"
        _live_label = "Latest range \u00b7 press Predict to start"
    return (
        '<style>'
        '.dashboard-overview{grid-template-columns:repeat(4,minmax(0,1fr)) !important;}'
        '.dashboard-overview-card-live{background:linear-gradient(135deg,#0F2E23 0%,#176B42 60%,#25A36A 100%) !important;border-color:#176B42 !important;}'
        '.dashboard-overview-card-live .dashboard-overview-value{color:#FFFFFF !important;}'
        '.dashboard-overview-card-live .dashboard-overview-label{color:#D7F0E1 !important;}'
        '.dashboard-overview-card-live .dashboard-overview-icon{background:rgba(255,255,255,.16) !important;}'
        '@media (max-width:1000px){.dashboard-overview{grid-template-columns:repeat(2,minmax(0,1fr)) !important;}}'
        '@media (max-width:700px){.dashboard-overview{grid-template-columns:1fr !important;}}'
        '</style>'
        '<div class="dashboard-overview-title">DASHBOARD OVERVIEW</div>'
        '<div class="dashboard-overview">'
        '<div class="dashboard-overview-card">'
        '<div class="dashboard-overview-icon">🚘</div>'
        '<div class="dashboard-overview-value">05</div>'
        '<div class="dashboard-overview-label">Vehicle categories</div>'
        '</div>'
        '<div class="dashboard-overview-card">'
        '<div class="dashboard-overview-icon">⚙️</div>'
        '<div class="dashboard-overview-value">12</div>'
        '<div class="dashboard-overview-label">Driving & vehicle inputs</div>'
        '</div>'
        '<div class="dashboard-overview-card">'
        '<div class="dashboard-overview-icon">📊</div>'
        '<div class="dashboard-overview-value">AI / ML</div>'
        '<div class="dashboard-overview-label">Range estimation model</div>'
        '</div>'
        '<div class="dashboard-overview-card dashboard-overview-card-live">'
        '<div class="dashboard-overview-icon">⚡</div>'
        f'<div class="dashboard-overview-value">{_latest}</div>'
        f'<div class="dashboard-overview-label">{_live_label}</div>'
        '</div>'
        '</div>'
    )


# Placeholder so the live card can be refreshed at the end of the run
dashboard_slot = st.empty()
dashboard_slot.markdown(_dashboard_html(), unsafe_allow_html=True)

# ============================================================
# 10. MODEL STATUS
# ============================================================

if model_error:
    st.error(
        "The prediction model could not be loaded. "
        "Check that model/ev_range_model.pkl exists."
    )
    st.code(model_error)
    st.stop()

# ============================================================
# 11. VEHICLE SELECTION
# ============================================================

st.markdown(
    '<div class="section-title">1. Select your vehicle</div>',
    unsafe_allow_html=True
)

st.caption("Select a vehicle using its logo.")

vehicle_names = list(VEHICLE_PROFILES.keys())
vehicle_columns = st.columns(5)

for column, vehicle_name in zip(vehicle_columns, vehicle_names):
    profile_data = VEHICLE_PROFILES[vehicle_name]

    is_selected = (
        st.session_state.selected_vehicle == vehicle_name
    )

    vehicle_key = vehicle_name.lower().replace(" ", "_")

    with column:
        with st.container(key=f"vehicle_logo_{vehicle_key}"):
            if st.button(
                profile_data["icon"],
                key=f"select_vehicle_{vehicle_key}",
                use_container_width=True,
                type="primary" if is_selected else "secondary",
                help=vehicle_name
            ):
                st.session_state.selected_vehicle = vehicle_name
                st.rerun()

        st.markdown(
            f'<div class="vehicle-name">{vehicle_name}</div>',
            unsafe_allow_html=True
        )

# SELECTED VEHICLE PROFILE

vehicle_type = st.session_state.selected_vehicle
profile = VEHICLE_PROFILES[vehicle_type]

st.caption(f"Selected: {profile['icon']} {vehicle_type}")

st.markdown(
    """
<style>
.veh-card{display:flex;align-items:center;gap:20px;flex-wrap:wrap;background:linear-gradient(135deg,#F3FAF6 0%,#FFFFFF 55%);border:1px solid #DCEAE1;border-left:6px solid #25A36A;border-radius:20px;padding:22px 26px;box-shadow:0 10px 28px rgba(19,67,43,.08);animation:vehfade .45s ease both;}
.veh-badge{width:68px;height:68px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:34px;background:radial-gradient(circle at 30% 25%,#FFFFFF,#DDF1E6);border:2px solid #BFE0CE;box-shadow:0 6px 16px rgba(37,163,106,.20);flex:0 0 auto;}
.veh-main{flex:1 1 220px;min-width:0;}
.veh-name{font-size:22px;font-weight:800;color:#173D2A !important;letter-spacing:-.3px;line-height:1.2;}
.veh-desc{font-size:14.5px;color:#3C5A49 !important;margin-top:3px;}
.veh-chips{display:flex;gap:10px;flex-wrap:wrap;flex:0 1 auto;}
.veh-chip{background:#FFFFFF;border:1px solid #D3E6DA;border-radius:14px;padding:10px 16px;text-align:center;min-width:104px;box-shadow:0 3px 10px rgba(19,67,43,.05);transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease;}
.veh-chip:hover{transform:translateY(-3px);border-color:#25A36A;box-shadow:0 10px 20px rgba(37,163,106,.16);}
.veh-chip-icon{font-size:17px;line-height:1;}
.veh-chip-value{font-size:17px;font-weight:800;color:#176B42 !important;margin-top:4px;line-height:1.1;}
.veh-chip-label{font-size:11px;font-weight:650;color:#52675B !important;margin-top:3px;letter-spacing:.3px;text-transform:uppercase;}
@keyframes vehfade{from{opacity:0;transform:translateY(8px);}to{opacity:1;transform:none;}}
@media (max-width:700px){.veh-card{padding:16px 16px;gap:14px;}.veh-chips{width:100%;}.veh-chip{flex:1 1 0;min-width:0;padding:9px 8px;}}
</style>
"""
    '<div class="veh-card">'
    f'<div class="veh-badge">{profile["icon"]}</div>'
    '<div class="veh-main">'
    f'<div class="veh-name">{vehicle_type}</div>'
    f'<div class="veh-desc">{profile["description"]}</div>'
    '</div>'
    '<div class="veh-chips">'
    '<div class="veh-chip"><div class="veh-chip-icon">🔋</div>'
    f'<div class="veh-chip-value">{profile["battery"]} kWh</div>'
    '<div class="veh-chip-label">Battery</div></div>'
    '<div class="veh-chip"><div class="veh-chip-icon">⚙️</div>'
    f'<div class="veh-chip-value">{profile["motor"]} kW</div>'
    '<div class="veh-chip-label">Motor</div></div>'
    '<div class="veh-chip"><div class="veh-chip-icon">⚖️</div>'
    f'<div class="veh-chip-value">{profile["weight"]} kg</div>'
    '<div class="veh-chip-label">Weight</div></div>'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# VEHICLE SPECIFICATIONS: ATTRACTIVE INPUT STYLING
# Scoped to the main page only; chatbot dialog, vehicle logos and
# launcher are untouched.
# ============================================================

st.markdown("""
<style>
/* Card that holds the specification inputs */
div[class*="st-key-spec_card"] {
    background: #FFFFFF;
    border: 1px solid #DCEAE1;
    border-radius: 20px;
    padding: 26px 28px 8px 28px;
    box-shadow: 0 10px 30px rgba(19, 67, 43, 0.08);
    background-image: linear-gradient(180deg, #F3FAF6 0%, #FFFFFF 90px);
}

/* Labels */
div[class*="st-key-spec_card"] div[data-testid="stWidgetLabel"] p {
    color: #173D2A !important;
    font-size: 13.5px !important;
    font-weight: 700 !important;
    letter-spacing: 0.2px;
}

/* Input and dropdown boxes */
div[class*="st-key-spec_card"] div[data-baseweb="input"],
div[class*="st-key-spec_card"] div[data-baseweb="select"] > div {
    background: #F7FBF8 !important;
    border: 1.5px solid #D3E6DA !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 6px rgba(19, 67, 43, 0.05);
    transition: border-color .18s ease, box-shadow .18s ease, transform .18s ease;
}
div[class*="st-key-spec_card"] div[data-baseweb="input"]:hover,
div[class*="st-key-spec_card"] div[data-baseweb="select"] > div:hover {
    border-color: #25A36A !important;
    box-shadow: 0 6px 16px rgba(37, 163, 106, 0.16);
    transform: translateY(-1px);
}
div[class*="st-key-spec_card"] div[data-baseweb="input"]:focus-within,
div[class*="st-key-spec_card"] div[data-baseweb="select"] > div:focus-within {
    border-color: #25A36A !important;
    background: #FFFFFF !important;
    box-shadow: 0 0 0 3px rgba(37, 163, 106, 0.22) !important;
}
div[class*="st-key-spec_card"] div[data-baseweb="input"] input {
    font-weight: 600;
}

/* + / - buttons */
div[class*="st-key-spec_card"] div[data-testid="stNumberInput"] button {
    background: #E3F1E8 !important;
    color: #176B42 !important;
    border: none !important;
    transition: background .15s ease, color .15s ease;
}
div[class*="st-key-spec_card"] div[data-testid="stNumberInput"] button:hover {
    background: #25A36A !important;
    color: #FFFFFF !important;
}

/* Slider: turn the default red into the app green */
div[class*="st-key-spec_card"] div[data-testid="stSlider"] div[data-baseweb="slider"] {
    filter: hue-rotate(150deg) saturate(0.9);
}
div[class*="st-key-spec_card"] div[data-testid="stSlider"] div[role="slider"] {
    box-shadow: 0 0 0 5px rgba(37, 163, 106, 0.18);
}
div[class*="st-key-spec_card"] div[data-testid="stSliderThumbValue"] {
    font-weight: 800 !important;
}

@media (max-width: 700px) {
    div[class*="st-key-spec_card"] { padding: 18px 16px 4px 16px; border-radius: 16px; }
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 12. VEHICLE SPECIFICATIONS
# ============================================================

st.markdown(
    '<div class="section-title">2. Vehicle specifications</div>',
    unsafe_allow_html=True
)

vehicle_key = vehicle_type.lower().replace(" ", "_")

with st.container(key="spec_card"):

    col1, col2, col3 = st.columns(3)

    with col1:
        battery_capacity = st.number_input(
            "Battery capacity (kWh)",
            min_value=0.1,
            max_value=500.0,
            value=float(profile["battery"]),
            step=0.5,
            key=f"battery_capacity_{vehicle_key}"
        )

        motor_power = st.number_input(
            "Motor power (kW)",
            min_value=0.1,
            max_value=1000.0,
            value=float(profile["motor"]),
            step=1.0,
            key=f"motor_power_{vehicle_key}"
        )

        vehicle_weight = st.number_input(
            "Vehicle weight (kg)",
            min_value=1.0,
            max_value=50000.0,
            value=float(profile["weight"]),
            step=10.0,
            key=f"vehicle_weight_{vehicle_key}"
        )

        avg_speed = st.number_input(
            "Average driving speed (km/h)",
            min_value=1.0,
            max_value=200.0,
            value=float(profile["speed"]),
            step=1.0,
            key=f"avg_speed_{vehicle_key}"
        )

    with col2:
        ambient_temperature = st.number_input(
            "Ambient temperature (°C)",
            min_value=-20.0,
            max_value=60.0,
            value=25.0,
            step=1.0,
            key=f"temperature_{vehicle_key}"
        )

        motor_efficiency = st.number_input(
            "Motor efficiency (%)",
            min_value=1.0,
            max_value=100.0,
            value=90.0,
            step=1.0,
            key=f"efficiency_{vehicle_key}"
        )

        passengers = st.number_input(
            "Number of passengers",
            min_value=1,
            max_value=100,
            value=int(profile["passengers"]),
            step=1,
            key=f"passengers_{vehicle_key}"
        )

        battery_age = st.number_input(
            "Battery age (years)",
            min_value=0.0,
            max_value=30.0,
            value=1.0,
            step=0.5,
            key=f"battery_age_{vehicle_key}"
        )

    with col3:
        battery_percentage = st.slider(
            "Remaining battery (%)",
            min_value=1,
            max_value=100,
            value=100,
            key=f"battery_percentage_{vehicle_key}"
        )

        ac_usage_label = st.selectbox(
            "Air conditioning",
            ["No", "Yes"],
            key=f"ac_usage_{vehicle_key}"
        )

        terrain_label = st.selectbox(
            "Terrain type",
            ["City / Flat Roads", "Hilly Roads", "Mixed Roads"],
            key=f"terrain_{vehicle_key}"
        )

        traffic_label = st.selectbox(
            "Traffic condition",
            ["Light Traffic", "Moderate Traffic", "Heavy Traffic"],
            key=f"traffic_{vehicle_key}"
        )

        driving_label = st.selectbox(
            "Driving style",
            [
                "Energy-saving Driving",
                "Normal Driving",
                "Quick Acceleration / Sporty Driving"
            ],
            key=f"driving_{vehicle_key}"
        )

    st.markdown("---")

    predict_button = st.button(
        "⚡ Predict EV Range",
        key="predict_ev_range_button",
        use_container_width=True
    )

# ============================================================
# 13. PREDICTION
# ============================================================

if predict_button:

    ac_mapping = {"No": 0, "Yes": 1}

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

    input_values = {
        "battery_capacity_kWh": battery_capacity,
        "motor_power_kW": motor_power,
        "vehicle_weight_kg": vehicle_weight,
        "avg_driving_speed_kmh": avg_speed,
        "ambient_temperature_C": ambient_temperature,
        "motor_efficiency_pct": motor_efficiency,
        "passengers": passengers,
        "battery_age_years": battery_age,
        "ac_usage": ac_mapping[ac_usage_label],
        "terrain_type": terrain_mapping[terrain_label],
        "traffic_condition": traffic_mapping[traffic_label],
        "driving_style": driving_mapping[driving_label]
    }

    input_data = pd.DataFrame(
        [[input_values[column] for column in FEATURES]],
        columns=FEATURES
    )

    try:
        full_range = float(model.predict(input_data)[0])

        if pd.isna(full_range) or full_range <= 0:
            st.error(
                "The model returned an invalid range prediction. "
                "Please check the entered values."
            )

        else:
            remaining_range = (
                full_range * battery_percentage / 100
            )

            history_record = {
                "Date and time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Vehicle": vehicle_type,
                "Battery (%)": battery_percentage,
                "Full range (km)": round(full_range, 2),
                "Available range (km)": round(remaining_range, 2),
                "Speed (km/h)": avg_speed,
                "Temperature (C)": ambient_temperature,
            }
            st.session_state.prediction_history.insert(0, history_record)
            st.session_state.prediction_history = st.session_state.prediction_history[:20]
            st.session_state.last_prediction = {
                "vehicle_type": vehicle_type,
                "profile": profile.copy(),
                "input_values": input_values.copy(),
                "full_range": full_range,
                "remaining_range": remaining_range,
                "battery_percentage": battery_percentage,
                "battery_capacity": battery_capacity,
                "motor_power": motor_power,
                "vehicle_weight": vehicle_weight,
                "avg_speed": avg_speed,
                "ambient_temperature": ambient_temperature,
                "motor_efficiency": motor_efficiency,
                "passengers": passengers,
                "battery_age": battery_age,
                "ac_usage_label": ac_usage_label,
                "terrain_label": terrain_label,
                "traffic_label": traffic_label,
                "driving_label": driving_label,
            }

            st.markdown("---")

            st.markdown(
                '<div class="section-title">'
                '3. Your EV range prediction'
                '</div>',
                unsafe_allow_html=True
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Estimated full range</div>
                    <div class="result-value">{full_range:.1f}</div>
                    <div class="result-unit">kilometres</div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Available battery</div>
                    <div class="result-value">{battery_percentage}%</div>
                    <div class="result-unit">remaining charge</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Estimated remaining range</div>
                    <div class="result-value">{remaining_range:.1f}</div>
                    <div class="result-unit">kilometres</div>
                </div>
                """, unsafe_allow_html=True)

            # CIRCULAR RANGE GAUGE
            gauge_col, gauge_text_col = st.columns([1, 2])
            with gauge_col:
                gauge_fig, gauge_ax = plt.subplots(figsize=(3.2, 3.2))
                gauge_ax.pie(
                    [battery_percentage, 100 - battery_percentage],
                    startangle=90,
                    counterclock=False,
                    colors=["#1D7549", "#E4EEE7"],
                    wedgeprops={"width": 0.22, "edgecolor": "#F7FAF8"}
                )
                gauge_ax.text(
                    0, 0.04, f"{battery_percentage}%",
                    ha="center", va="center",
                    fontsize=25, fontweight="bold", color="#17452E"
                )
                gauge_ax.text(
                    0, -0.22, "BATTERY LEFT",
                    ha="center", va="center",
                    fontsize=8, color="#52675B"
                )
                gauge_ax.set(aspect="equal")
                gauge_fig.patch.set_alpha(0)
                st.pyplot(gauge_fig, use_container_width=False)
                plt.close(gauge_fig)
            with gauge_text_col:
                st.markdown("### Your estimated driving capability")
                st.markdown(
                    f"With **{battery_percentage}%** battery remaining, "
                    f"the model estimates approximately **{remaining_range:.1f} km** "
                    "of available driving range."
                )
                st.caption(
                    "The circular indicator represents the battery percentage entered, "
                    "not a measured battery-health score."
                )

            # TRIP SNAPSHOT (added): hero card + metric tiles
            # Values are derived only from the existing inputs and the
            # existing model result; the model itself is not changed.
            _snap_pct = max(0, min(100, int(battery_percentage)))
            _snap_usable_kwh = battery_capacity * _snap_pct / 100
            _snap_wh_km = (
                battery_capacity * 1000 / full_range if full_range > 0 else 0
            )
            _snap_hours = (
                remaining_range / avg_speed if avg_speed > 0 else 0
            )
            _snap_h = int(_snap_hours)
            _snap_m = int(round((_snap_hours - _snap_h) * 60))
            if _snap_m == 60:
                _snap_h, _snap_m = _snap_h + 1, 0

            st.markdown(
                """
<style>
.snap-hero{background:radial-gradient(circle at 90% 10%,rgba(255,255,255,.16),transparent 40%),linear-gradient(115deg,#0F2E23 0%,#176B42 58%,#25A36A 100%);border-radius:20px;padding:24px 28px;color:#fff;box-shadow:0 14px 34px rgba(19,83,52,.20);margin:6px 0 14px 0;animation:snapfade .6s ease both;}
.snap-hero-top{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;flex-wrap:wrap;}
.snap-hero-label{font-size:12.5px;letter-spacing:1.6px;text-transform:uppercase;opacity:.85;font-weight:650;}
.snap-hero-value{font-size:54px;font-weight:850;line-height:1.05;letter-spacing:-1.5px;color:#fff !important;}
.snap-hero-unit{font-size:18px;font-weight:600;opacity:.9;margin-left:6px;}
.snap-hero-note{font-size:13.5px;opacity:.9;max-width:300px;text-align:right;}
.snap-battery{display:flex;align-items:center;gap:10px;margin-top:16px;}
.snap-battery-shell{flex:1;height:18px;border:2px solid rgba(255,255,255,.85);border-radius:8px;padding:2px;}
.snap-battery-fill{height:100%;border-radius:5px;background:linear-gradient(90deg,#B8F2D2,#FFFFFF);}
.snap-battery-cap{width:6px;height:10px;background:rgba(255,255,255,.85);border-radius:0 3px 3px 0;margin-left:-8px;}
.snap-battery-pct{font-weight:750;font-size:14px;min-width:42px;text-align:right;}
.snap-tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:10px;}
.snap-tile{background:#FFFFFF;border:1px solid #DCEAE1;border-left:4px solid #25A36A;border-radius:16px;padding:16px 18px;box-shadow:0 7px 20px rgba(19,67,43,.06);animation:snapfade .6s ease both;transition:transform .18s ease;}
.snap-tile:hover{transform:translateY(-2px);}
.snap-tile-icon{font-size:20px;margin-bottom:6px;}
.snap-tile-value{font-size:26px;font-weight:800;color:#173D2A !important;line-height:1.1;}
.snap-tile-label{font-size:12.5px;color:#4A6657 !important;margin-top:4px;}
@keyframes snapfade{from{opacity:0;transform:translateY(8px);}to{opacity:1;transform:none;}}
@media (max-width:700px){.snap-hero{padding:18px 18px;}.snap-hero-value{font-size:40px;}.snap-hero-note{text-align:left;}.snap-tiles{grid-template-columns:1fr;}}
</style>
""",
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="snap-hero">'
                '<div class="snap-hero-top">'
                '<div>'
                '<div class="snap-hero-label">Your range right now</div>'
                f'<div class="snap-hero-value">{remaining_range:.0f}'
                '<span class="snap-hero-unit">km</span></div>'
                '</div>'
                '<div class="snap-hero-note">'
                f'Out of about {full_range:.0f} km on a full battery'
                '</div>'
                '</div>'
                '<div class="snap-battery">'
                '<div class="snap-battery-shell">'
                f'<div class="snap-battery-fill" style="width:{_snap_pct}%;"></div>'
                '</div>'
                '<div class="snap-battery-cap"></div>'
                f'<div class="snap-battery-pct">{_snap_pct}%</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="snap-tiles">'
                '<div class="snap-tile">'
                '<div class="snap-tile-icon">⚡</div>'
                f'<div class="snap-tile-value">{_snap_wh_km:.0f} Wh/km</div>'
                '<div class="snap-tile-label">Energy per kilometre (full battery)</div>'
                '</div>'
                '<div class="snap-tile">'
                '<div class="snap-tile-icon">⏱️</div>'
                f'<div class="snap-tile-value">{_snap_h}h {_snap_m:02d}m</div>'
                f'<div class="snap-tile-label">Driving time at {avg_speed:.0f} km/h</div>'
                '</div>'
                '<div class="snap-tile">'
                '<div class="snap-tile-icon">🔋</div>'
                f'<div class="snap-tile-value">{_snap_usable_kwh:.2f} kWh</div>'
                '<div class="snap-tile-label">Energy currently in the battery</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True
            )

            # RANGE CHART

            st.markdown("### Range comparison")

            fig, ax = plt.subplots(figsize=(9, 3.2))

            labels = [
                "Full battery range",
                "Current battery range"
            ]

            values = [full_range, remaining_range]

            bars = ax.barh(labels, values, height=0.48)

            ax.set_xlabel("Estimated range (km)")
            ax.set_xlim(0, max(full_range * 1.15, 1))

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)

            for bar, value in zip(bars, values):
                ax.text(
                    value + full_range * 0.015,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.1f} km",
                    va="center",
                    fontsize=10
                )

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # MODEL-BASED DRIVING CONDITION ANALYTICS
            st.markdown("### Driving condition impact explorer")
            st.caption(
                "These are model estimates generated by changing one input at a time. "
                "They show how this trained model responds to the selected scenarios."
            )
            scenario_rows = []
            scenario_labels = []

            scenario_specs = [
                ("Current conditions", {}),
                ("AC off", {"ac_usage": 0}),
                ("AC on", {"ac_usage": 1}),
                ("Light traffic", {"traffic_condition": 0}),
                ("Heavy traffic", {"traffic_condition": 2}),
                ("Flat roads", {"terrain_type": 0}),
                ("Hilly roads", {"terrain_type": 1}),
                ("Lower speed (30 km/h)", {"avg_driving_speed_kmh": 30}),
                ("Higher speed (80 km/h)", {"avg_driving_speed_kmh": 80}),
            ]

            for scenario_name, overrides in scenario_specs:
                scenario_values = input_values.copy()
                scenario_values.update(overrides)
                scenario_frame = pd.DataFrame(
                    [[scenario_values[column] for column in FEATURES]],
                    columns=FEATURES
                )
                try:
                    scenario_prediction = float(model.predict(scenario_frame)[0])
                    scenario_rows.append(scenario_prediction)
                    scenario_labels.append(scenario_name)
                except Exception:
                    continue

            if scenario_rows:
                scenario_fig, scenario_ax = plt.subplots(figsize=(10, 4.2))
                scenario_ax.barh(scenario_labels[::-1], scenario_rows[::-1], color="#238653")
                scenario_ax.set_xlabel("Model-estimated full range (km)")
                scenario_ax.set_title("How selected conditions affect the model output")
                scenario_ax.spines["top"].set_visible(False)
                scenario_ax.spines["right"].set_visible(False)
                scenario_ax.grid(axis="x", alpha=0.2)
                scenario_ax.set_axisbelow(True)
                scenario_fig.tight_layout()
                st.pyplot(scenario_fig, use_container_width=True)
                plt.close(scenario_fig)

            # TRAINING DATA RANGE CHECK

            st.markdown("### Input data check")

            if dataset is not None:
                warnings = []

                for column in FEATURES:
                    if column in dataset.columns:
                        minimum = dataset[column].min()
                        maximum = dataset[column].max()
                        entered = input_values[column]

                        if pd.notna(minimum) and pd.notna(maximum):
                            if entered < minimum or entered > maximum:
                                warnings.append(
                                    f"{column}: entered value {entered} "
                                    f"is outside the dataset range "
                                    f"({minimum} to {maximum})."
                                )

                if warnings:
                    st.warning(
                        "Some inputs are outside the training dataset "
                        "ranges. The prediction may be less reliable."
                    )

                    for warning in warnings:
                        st.write(f"- {warning}")

                else:
                    st.success(
                        "All checked inputs are within the available "
                        "training dataset ranges."
                    )

            else:
                st.info(
                    "Training dataset is unavailable. "
                    "Input range checking could not be performed."
                )

            # DISCLAIMER

            st.markdown("""
            <div class="info-card">
                <strong>Note about this prediction</strong><br><br>
                This is a machine-learning estimate, not a guaranteed
                real-world driving distance. Actual range depends on
                vehicle condition, battery health, road conditions,
                weather, traffic, and driving behaviour.
            </div>
            """, unsafe_allow_html=True)

    except Exception as error:
        st.error("Unable to generate the prediction.")
        st.exception(error)

# ============================================================
# PERSISTENT COMPARISON AND PDF REPORT
# ============================================================

if st.session_state.get("last_prediction"):
    saved = st.session_state.last_prediction
    st.markdown("---")

    # ========================================================
    # TRIP CHECKER + CHARGING PLANNER (added)
    # Uses only the saved prediction; the model is not changed.
    # ========================================================
    st.markdown(
        """
<style>
.plan-status{border-radius:16px;padding:16px 18px;margin:6px 0 10px 0;border:1px solid;animation:planfade .5s ease both;}
.plan-ok{background:#EAF6EF;border-color:#BFE0CE;border-left:5px solid #25A36A;}
.plan-warn{background:#FFF6E3;border-color:#F1DDAA;border-left:5px solid #E0A526;}
.plan-bad{background:#FDEDEC;border-color:#F0C5C1;border-left:5px solid #D9534F;}
.plan-title{font-size:17px;font-weight:800;color:#173D2A !important;margin-bottom:4px;}
.plan-text{font-size:13.5px;color:#3C5A49 !important;}
.plan-bar{height:10px;background:#E4EEE7;border-radius:6px;margin-top:10px;overflow:hidden;}
.plan-bar-fill{height:100%;border-radius:6px;background:linear-gradient(90deg,#176B42,#25A36A);}
.plan-stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:6px;}
.plan-stat{background:#FFFFFF;border:1px solid #DCEAE1;border-radius:14px;padding:12px 14px;text-align:center;}
.plan-stat-value{font-size:20px;font-weight:800;color:#173D2A !important;line-height:1.15;}
.plan-stat-label{font-size:11.5px;color:#4A6657 !important;margin-top:3px;}
@keyframes planfade{from{opacity:0;transform:translateY(6px);}to{opacity:1;transform:none;}}
</style>
""",
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">4. Trip checker and charging planner</div>',
        unsafe_allow_html=True
    )

    _pl_full = float(saved["full_range"])
    _pl_cap = float(saved["battery_capacity"])
    _pl_pct = float(saved["battery_percentage"])
    _pl_range = float(saved["remaining_range"])

    trip_col, charge_col = st.columns(2)

    # ---------------- TRIP CHECKER ----------------
    with trip_col:
        st.markdown("#### 🧭 Trip checker")
        trip_km = st.number_input(
            "Trip distance (km)",
            min_value=0.0,
            value=20.0,
            step=1.0,
            key="planner_trip_km"
        )
        round_trip = st.checkbox("Round trip (go and return)", key="planner_round_trip")

        _trip_total = trip_km * (2 if round_trip else 1)
        _trip_used_pct = _trip_total / _pl_full * 100
        _trip_left_pct = _pl_pct - _trip_used_pct

        if _trip_total == 0:
            st.caption("Enter a trip distance to check it against your current battery.")
        elif _trip_left_pct >= 10:
            st.markdown(
                '<div class="plan-status plan-ok">'
                '<div class="plan-title">✅ You can make this trip</div>'
                f'<div class="plan-text">{_trip_total:.1f} km uses about '
                f'{_trip_used_pct:.0f}% of the battery. You would arrive with '
                f'about {_trip_left_pct:.0f}%.</div>'
                f'<div class="plan-bar"><div class="plan-bar-fill" style="width:{max(0, min(100, _trip_left_pct)):.0f}%;"></div></div>'
                '</div>',
                unsafe_allow_html=True
            )
        elif _trip_left_pct >= 0:
            st.markdown(
                '<div class="plan-status plan-warn">'
                '<div class="plan-title">⚠️ Possible, but tight</div>'
                f'<div class="plan-text">{_trip_total:.1f} km uses about '
                f'{_trip_used_pct:.0f}% of the battery, leaving only about '
                f'{_trip_left_pct:.0f}%. Plan a charge if you can.</div>'
                f'<div class="plan-bar"><div class="plan-bar-fill" style="width:{max(0, min(100, _trip_left_pct)):.0f}%;"></div></div>'
                '</div>',
                unsafe_allow_html=True
            )
        else:
            _short_km = _trip_total - _pl_range
            st.markdown(
                '<div class="plan-status plan-bad">'
                '<div class="plan-title">❌ Not enough battery</div>'
                f'<div class="plan-text">You are about {_short_km:.1f} km short. '
                f'Your current range is about {_pl_range:.1f} km, and the trip '
                f'needs {_trip_total:.1f} km. You need to charge first.</div>'
                '</div>',
                unsafe_allow_html=True
            )
        st.caption(
            "Based on the model's estimate. Under 10% remaining is flagged as tight."
        )

    # ---------------- CHARGING PLANNER ----------------
    with charge_col:
        st.markdown("#### 🔌 Charging planner")
        charger_kw = st.number_input(
            "Charger power (kW)",
            min_value=0.1,
            value=3.3,
            step=0.1,
            key="planner_charger_kw"
        )
        target_pct = st.slider(
            "Charge up to (%)",
            min_value=1,
            max_value=100,
            value=100,
            key="planner_target_pct"
        )
        price_kwh = st.number_input(
            "Electricity price (per kWh)",
            min_value=0.0,
            value=8.0,
            step=0.5,
            key="planner_price_kwh"
        )

        if target_pct <= _pl_pct:
            st.markdown(
                '<div class="plan-status plan-ok">'
                '<div class="plan-title">🔋 Already there</div>'
                f'<div class="plan-text">Your battery ({_pl_pct:.0f}%) is already at '
                f'or above {target_pct}%. No charging needed.</div>'
                '</div>',
                unsafe_allow_html=True
            )
        else:
            _ch_eff = 0.90
            _ch_added_kwh = _pl_cap * (target_pct - _pl_pct) / 100
            _ch_grid_kwh = _ch_added_kwh / _ch_eff
            _ch_hours = _ch_grid_kwh / charger_kw
            _ch_h = int(_ch_hours)
            _ch_m = int(round((_ch_hours - _ch_h) * 60))
            if _ch_m == 60:
                _ch_h, _ch_m = _ch_h + 1, 0
            _ch_cost = _ch_grid_kwh * price_kwh
            _ch_gain_km = _pl_full * (target_pct - _pl_pct) / 100
            st.markdown(
                '<div class="plan-stats">'
                '<div class="plan-stat">'
                f'<div class="plan-stat-value">{_ch_h}h {_ch_m:02d}m</div>'
                '<div class="plan-stat-label">Charging time</div></div>'
                '<div class="plan-stat">'
                f'<div class="plan-stat-value">{_ch_cost:.2f}</div>'
                '<div class="plan-stat-label">Estimated cost</div></div>'
                '<div class="plan-stat">'
                f'<div class="plan-stat-value">+{_ch_gain_km:.0f} km</div>'
                '<div class="plan-stat-label">Range gained</div></div>'
                '</div>',
                unsafe_allow_html=True
            )
            st.caption(
                f"Charging {_pl_pct:.0f}% to {target_pct}% adds about "
                f"{_ch_added_kwh:.2f} kWh to the battery. Assumes 90% charging "
                "efficiency. Real charging slows near 100%, so treat this as an estimate."
            )

    # ========================================================
    # SPEED SWEET SPOT (added)
    # Re-uses the existing model on the saved inputs, changing only speed.
    # ========================================================
    st.markdown("---")
    st.markdown(
        '<div class="section-title">5. Your speed sweet spot</div>',
        unsafe_allow_html=True
    )

    try:
        _sw_col = "avg_driving_speed_kmh"
        _sw_lo, _sw_hi = 10.0, 100.0
        if dataset is not None and _sw_col in dataset.columns:
            _sw_lo = float(dataset[_sw_col].min())
            _sw_hi = float(dataset[_sw_col].max())
        _sw_lo = max(5.0, _sw_lo)
        if _sw_hi - _sw_lo < 10:
            _sw_hi = _sw_lo + 10

        _sw_speeds = [
            _sw_lo + (_sw_hi - _sw_lo) * i / 24 for i in range(25)
        ]
        _sw_rows = []
        for _sp in _sw_speeds:
            _row = saved["input_values"].copy()
            _row[_sw_col] = _sp
            _sw_rows.append([_row[c] for c in FEATURES])
        _sw_frame = pd.DataFrame(_sw_rows, columns=FEATURES)
        _sw_ranges = [float(v) for v in model.predict(_sw_frame)]

        _sw_best_i = max(range(len(_sw_ranges)), key=lambda i: _sw_ranges[i])
        _sw_best_speed = _sw_speeds[_sw_best_i]
        _sw_best_range = _sw_ranges[_sw_best_i]
        _sw_user_speed = float(saved["avg_speed"])
        _sw_user_range = float(saved["full_range"])
        _sw_gain = _sw_best_range - _sw_user_range

        sweet_fig, sweet_ax = plt.subplots(figsize=(9, 3.6))
        sweet_ax.fill_between(_sw_speeds, _sw_ranges, color="#25A36A", alpha=0.16)
        sweet_ax.plot(
            _sw_speeds, _sw_ranges,
            color="#176B42", linewidth=3, solid_capstyle="round"
        )
        sweet_ax.scatter(
            [_sw_best_speed], [_sw_best_range],
            s=170, color="#F2B632", edgecolor="#FFFFFF", linewidth=2, zorder=5
        )
        sweet_ax.annotate(
            f"Best: {_sw_best_range:.0f} km",
            (_sw_best_speed, _sw_best_range),
            textcoords="offset points", xytext=(0, 14),
            ha="center", fontsize=10, fontweight="bold", color="#17452E"
        )
        sweet_ax.scatter(
            [_sw_user_speed], [_sw_user_range],
            s=110, color="#0F2E23", edgecolor="#FFFFFF", linewidth=2, zorder=6
        )
        sweet_ax.annotate(
            "You",
            (_sw_user_speed, _sw_user_range),
            textcoords="offset points", xytext=(0, -20),
            ha="center", fontsize=10, fontweight="bold", color="#0F2E23"
        )
        _sw_pad = (max(_sw_ranges) - min(_sw_ranges)) * 0.25 or 1
        sweet_ax.set_ylim(
            max(0, min(_sw_ranges) - _sw_pad), max(_sw_ranges) + _sw_pad
        )
        sweet_ax.set_xlabel("Average driving speed (km/h)", color="#3C5A49")
        sweet_ax.set_ylabel("Estimated full range (km)", color="#3C5A49")
        sweet_ax.tick_params(colors="#52675B")
        for _side in ("top", "right"):
            sweet_ax.spines[_side].set_visible(False)
        for _side in ("left", "bottom"):
            sweet_ax.spines[_side].set_color("#CFE0D5")
        sweet_ax.grid(alpha=0.18)
        sweet_ax.set_axisbelow(True)
        sweet_fig.patch.set_alpha(0)
        sweet_ax.set_facecolor("none")
        sweet_fig.tight_layout()
        st.pyplot(sweet_fig, use_container_width=True)
        plt.close(sweet_fig)

        if abs(_sw_gain) < 0.5:
            _sw_msg = "You are already driving at the model's most efficient speed."
        else:
            _sw_msg = (
                f"Driving at about {_sw_best_speed:.0f} km/h instead of "
                f"{_sw_user_speed:.0f} km/h could add roughly {_sw_gain:.1f} km "
                "of full-battery range."
            )

        st.markdown(
            '<div class="plan-stats">'
            '<div class="plan-stat">'
            f'<div class="plan-stat-value">{_sw_best_speed:.0f} km/h</div>'
            '<div class="plan-stat-label">Most efficient speed</div></div>'
            '<div class="plan-stat">'
            f'<div class="plan-stat-value">{_sw_user_speed:.0f} km/h</div>'
            '<div class="plan-stat-label">Your speed</div></div>'
            '<div class="plan-stat">'
            f'<div class="plan-stat-value">{_sw_gain:+.1f} km</div>'
            '<div class="plan-stat-label">Possible range change</div></div>'
            '</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            f'<div class="plan-status plan-ok"><div class="plan-text">{_sw_msg}</div></div>',
            unsafe_allow_html=True
        )
        st.caption(
            "Only speed changes; every other input stays as you entered it. "
            "The curve covers the speed range found in the training data and "
            "is the model's estimate, not a measured result."
        )
    except Exception as sweet_error:
        st.info("The speed sweet-spot chart is not available for this prediction.")

    st.markdown("---")
    st.markdown("### Compare another vehicle")
    st.caption(
        "Compare another built-in vehicle profile under the same driving conditions."
    )
    comparison_options = [
        name for name in VEHICLE_PROFILES if name != saved["vehicle_type"]
    ]
    compare_vehicle = st.selectbox(
        "Choose a second vehicle",
        comparison_options,
        key="comparison_vehicle"
    )
    if st.button("Compare vehicle ranges", key="compare_vehicle_button"):
        compare_profile = VEHICLE_PROFILES[compare_vehicle]
        compare_values = saved["input_values"].copy()
        compare_values.update({
            "battery_capacity_kWh": compare_profile["battery"],
            "motor_power_kW": compare_profile["motor"],
            "vehicle_weight_kg": compare_profile["weight"],
            "passengers": compare_profile["passengers"],
        })
        compare_frame = pd.DataFrame(
            [[compare_values[column] for column in FEATURES]],
            columns=FEATURES
        )
        try:
            compare_full_range = float(model.predict(compare_frame)[0])
            compare_available_range = (
                compare_full_range * saved["battery_percentage"] / 100
            )
            compare_col1, compare_col2 = st.columns(2)
            with compare_col1:
                st.metric(
                    f'{saved["vehicle_type"]} available range',
                    f'{saved["remaining_range"]:.1f} km'
                )
            with compare_col2:
                st.metric(
                    f"{compare_vehicle} available range",
                    f"{compare_available_range:.1f} km",
                    delta=f"{compare_available_range - saved['remaining_range']:+.1f} km"
                )
            st.caption(
                "The comparison uses each profile's default battery, motor, weight "
                "and passenger values; other driving inputs are held constant."
            )
        except Exception as compare_error:
            st.error("Could not compare the selected vehicle.")
            st.exception(compare_error)

    # Create the PDF from the most recent prediction and keep the button visible.
    report_buffer = BytesIO()
    report_fig = plt.figure(figsize=(8.27, 11.69))
    report_fig.text(
        0.10, 0.94, "EV RANGE PREDICTION REPORT",
        fontsize=18, fontweight="bold", color="#17452E"
    )
    report_fig.text(
        0.10, 0.90, f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        fontsize=9, color="#52675B"
    )
    report_fig.text(0.10, 0.84, f'Vehicle: {saved["vehicle_type"]}', fontsize=13)
    report_fig.text(
        0.10, 0.79, f'Estimated full range: {saved["full_range"]:.1f} km',
        fontsize=13, fontweight="bold"
    )
    report_fig.text(
        0.10, 0.75, f'Battery remaining: {saved["battery_percentage"]}%',
        fontsize=12
    )
    report_fig.text(
        0.10, 0.71, f'Estimated available range: {saved["remaining_range"]:.1f} km',
        fontsize=13, fontweight="bold", color="#176B42"
    )
    report_fig.text(0.10, 0.64, "Vehicle and driving inputs", fontsize=12,
                    fontweight="bold")
    report_lines = [
        f'Battery capacity: {saved["battery_capacity"]} kWh',
        f'Motor power: {saved["motor_power"]} kW',
        f'Vehicle weight: {saved["vehicle_weight"]} kg',
        f'Average speed: {saved["avg_speed"]} km/h',
        f'Ambient temperature: {saved["ambient_temperature"]} C',
        f'Motor efficiency: {saved["motor_efficiency"]}%',
        f'Passengers: {saved["passengers"]}',
        f'Battery age: {saved["battery_age"]} years',
        f'Air conditioning: {saved["ac_usage_label"]}',
        f'Terrain: {saved["terrain_label"]}',
        f'Traffic: {saved["traffic_label"]}',
        f'Driving style: {saved["driving_label"]}',
    ]
    for line_index, line in enumerate(report_lines):
        report_fig.text(0.12, 0.60 - line_index * 0.027, line, fontsize=10)
    report_fig.text(
        0.10, 0.20,
        "Disclaimer: This is a machine-learning estimate for educational and "
        "informational use. Actual range may vary with real conditions.",
        fontsize=9, wrap=True, color="#52675B"
    )
    # No axes are created for this text-only PDF page, so no axis call is needed.
    with PdfPages(report_buffer) as pdf:
        pdf.savefig(report_fig, bbox_inches="tight")
    plt.close(report_fig)
    st.download_button(
        "Download prediction report (PDF)",
        data=report_buffer.getvalue(),
        file_name="EV_Range_Prediction_Report.pdf",
        mime="application/pdf",
        use_container_width=True
    )

# ============================================================
# 14. PREDICTION HISTORY
# ============================================================

st.markdown("---")
st.markdown(
    '<div class="section-title">Your recent predictions</div>',
    unsafe_allow_html=True
)
if st.session_state.prediction_history:
    history_df = pd.DataFrame(st.session_state.prediction_history)
    st.markdown(
        '<div class="ev-history-wrap">'
        + history_df.to_html(index=False, border=0, classes="ev-history-table").replace("\n", "")
        + '</div>',
        unsafe_allow_html=True
    )
    st.download_button(
        "Download prediction history (CSV)",
        data=history_df.to_csv(index=False).encode("utf-8"),
        file_name="EV_Prediction_History.csv",
        mime="text/csv"
    )
    if st.button("Clear prediction history"):
        st.session_state.prediction_history = []
        st.rerun()
else:
    st.info("Your predictions will appear here after you calculate an EV range.")

# ============================================================
# 15. ABOUT THE PROJECT
# ============================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">About this project</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="info-card">
        <strong>🔋 EV Range Prediction</strong><br><br>
        This application uses a trained machine-learning model
        to estimate electric vehicle driving range based on
        vehicle specifications and driving conditions.
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <strong>⚡ EV Assistant</strong><br><br>
        The built-in assistant provides predefined answers
        about electric vehicles, battery capacity, charging,
        driving conditions, and the range predictor.
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 16. FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    EV Range Predictor · Machine Learning Project<br>
    Estimates are for educational and informational purposes.
</div>
""", unsafe_allow_html=True)

# Refresh the live dashboard card now that any new prediction is saved
dashboard_slot.markdown(_dashboard_html(), unsafe_allow_html=True)
