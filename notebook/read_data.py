
import pandas as pd

# Load the new EV dataset
data = pd.read_csv("dataset/india_ev_range_dataset.csv")

print("Real EV Dataset Loaded Successfully!")

print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns.tolist())

print("\nFirst 5 Records:")
print(data.head())

print("\nDataset Information:")
data.info()
print("\nMissing Values:")
print(data.isnull().sum())

print("\nStatistical Summary:")
print(data.describe())

print("\nUnique EV Manufacturers:")
print(data["make"].nunique())

print("\nUnique EV Models:")
print(data["model"].nunique())