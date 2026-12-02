
import pandas as pd

data = pd.read_csv("dataset/india_ev_range_dataset.csv")

for column in ["terrain_type", "traffic_condition", "driving_style", "ac_usage"]:
    print(f"\n{column} unique values:")
    print(data[column].unique())

print("\nSample records:")
print(data[[
    "terrain_type",
    "traffic_condition",
    "driving_style",
    "ac_usage"
]].head(15).to_string(index=False))

