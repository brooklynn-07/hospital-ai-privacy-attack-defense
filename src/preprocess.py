
import pandas as pd

# Load the original dataset
data = pd.read_csv("data/diabetic_data.csv")

print("Original shape:", data.shape)

# Step 1: Remove invalid discharge records
invalid_discharge = [11, 13, 14, 19, 20, 21]

data = data[
    ~data["discharge_disposition_id"].isin(invalid_discharge)
]

# Step 2: Remove invalid gender records
data = data[
    data["gender"] != "Unknown/Invalid"
]

# Step 3: Remove columns with too much missing
# information or that are not useful for our model
columns_to_drop = [
    "weight",
    "payer_code",
    "medical_specialty",
    "encounter_id"
]

data = data.drop(columns=columns_to_drop)

# Step 4: Replace question marks with missing values
data = data.replace("?", pd.NA)

# Step 5: Save the cleaned dataset
data.to_csv("results/cleaned_hospital_data.csv", index=False)

print("\nCleaned dataset shape:", data.shape)
print("\nRemaining columns:", len(data.columns))
print("\nReadmission distribution:")
print(data["readmitted"].value_counts())

print("\nCleaned dataset saved successfully!")
