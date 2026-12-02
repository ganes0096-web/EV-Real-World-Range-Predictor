import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load dataset
data = pd.read_csv("dataset/india_ev_range_dataset.csv")

# Select input features
features = [
    "battery_capacity_kWh",
    "motor_power_kW",
    "vehicle_weight_kg",
    "avg_driving_speed_kmh",
    "ambient_temperature_C",
    "motor_efficiency_pct",
    "passengers",
    "battery_age_years",
    "terrain_type",
    "traffic_condition",
    "driving_style",
    "ac_usage"
]

X = data[features]
y = data["real_world_range_km"]

# Separate numerical and categorical features
categorical_features = [
    "terrain_type",
    "traffic_condition",
    "driving_style"
]

numerical_features = [
    col for col in features if col not in categorical_features
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
        ("numerical", "passthrough", numerical_features)
    ]
)

# Create model pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model.fit(X_train, y_train)
import joblib

joblib.dump(model, "model/ev_range_model.pkl")

print("Model Saved Successfully!")

# Predict
predictions = model.predict(X_test)

# Evaluate
print("Improved Model Training Completed!")
print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

