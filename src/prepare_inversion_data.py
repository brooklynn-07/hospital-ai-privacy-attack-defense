
import pandas as pd
import numpy as np
import joblib

# Load the trained model
model = joblib.load("models/hospital_model.pkl")

# Load cleaned dataset
data = pd.read_csv("results/cleaned_hospital_data.csv")

# Get the exact features used during model training
model_features = list(model.feature_names_in_)

# Hidden features to recover
hidden_features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications",
    "A1Cresult"
]

# Check that all model features exist in the dataset
missing_features = [
    feature for feature in model_features
    if feature not in data.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

# Prepare complete model input
X_complete = data[model_features].copy()

# Prepare actual hidden values for evaluation
Y_actual = data[hidden_features].copy()

# Save both datasets
X_complete.to_csv(
    "results/inversion_model_input.csv",
    index=False
)

Y_actual.to_csv(
    "results/inversion_actual_hidden.csv",
    index=False
)

print("Inversion data preparation completed!")
print("Complete model input shape:", X_complete.shape)
print("Actual hidden feature shape:", Y_actual.shape)
print("Model input feature count:", len(model_features))

print("\nSaved files:")
print("- results/inversion_model_input.csv")
print("- results/inversion_actual_hidden.csv")
