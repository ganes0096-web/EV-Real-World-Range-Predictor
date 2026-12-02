import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("dataset/india_ev_range_dataset.csv")

# Select numerical columns
numeric_data = data.select_dtypes(include="number")

# Calculate correlation
correlation = numeric_data.corr()

# Display correlation with range
print("\nCorrelation with Real World Range:")
print(correlation["real_world_range_km"].sort_values(ascending=False))

# Plot heatmap
plt.figure(figsize=(14, 10))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")

plt.title("EV Dataset Correlation Heatmap")
plt.tight_layout()
plt.show()