import pandas as pd
import matplotlib.pyplot as plt

# Load the new EV dataset
data = pd.read_csv("dataset/india_ev_range_dataset.csv")

# Create three graphs
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Graph 1: Battery vs Range
axes[0].scatter(
    data["battery_capacity_kWh"],
    data["real_world_range_km"]
)
axes[0].set_title("Battery Capacity vs Range")
axes[0].set_xlabel("Battery Capacity (kWh)")
axes[0].set_ylabel("Real World Range (km)")
axes[0].grid(True)

# Graph 2: Speed vs Range
axes[1].scatter(
    data["avg_driving_speed_kmh"],
    data["real_world_range_km"]
)
axes[1].set_title("Driving Speed vs Range")
axes[1].set_xlabel("Average Speed (km/h)")
axes[1].set_ylabel("Real World Range (km)")
axes[1].grid(True)

# Graph 3: Temperature vs Range
axes[2].scatter(
    data["ambient_temperature_C"],
    data["real_world_range_km"]
)
axes[2].set_title("Temperature vs Range")
axes[2].set_xlabel("Temperature (C)")
axes[2].set_ylabel("Real World Range (km)")
axes[2].grid(True)

plt.tight_layout()
plt.show()
