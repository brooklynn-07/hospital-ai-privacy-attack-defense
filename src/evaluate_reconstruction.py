
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error

actual = pd.read_csv("results/attack_sample_input.csv")
predicted = pd.read_csv("results/inversion_predictions.csv")

numerical_features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications"
]

print("INDIVIDUAL RECONSTRUCTION EVALUATION")
print("-----------------------------------")

for feature in numerical_features:

    exact_matches = (
        actual[feature] == predicted[feature]
    ).sum()

    accuracy = exact_matches / len(actual) * 100

    mae = mean_absolute_error(
        actual[feature],
        predicted[feature]
    )

    print(f"\nFeature: {feature}")
    print(f"Exact matches: {exact_matches}/{len(actual)}")
    print(f"Exact-match percentage: {accuracy:.2f}%")
    print(f"Mean Absolute Error: {mae:.4f}")

# Evaluate categorical feature
feature = "A1Cresult"

actual_values = (
    actual[feature].fillna("MISSING").astype(str)
)

predicted_values = (
    predicted[feature].fillna("MISSING").astype(str)
)

exact_matches = (actual_values == predicted_values).sum()
accuracy = exact_matches / len(actual) * 100

print(f"\nFeature: {feature}")
print(f"Exact matches: {exact_matches}/{len(actual)}")
print(f"Exact-match percentage: {accuracy:.2f}%")

print("\nReconstruction evaluation completed!")
