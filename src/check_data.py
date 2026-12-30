import pandas as pd

# Load the hospital dataset
data = pd.read_csv("data/diabetic_data.csv")

# Display dataset information
print("Dataset shape:", data.shape)

print("\nFirst five rows:")
print(data.head())

print("\nColumn names:")
print(data.columns.tolist())

print("\nReadmission categories:")
print(data["readmitted"].value_counts())