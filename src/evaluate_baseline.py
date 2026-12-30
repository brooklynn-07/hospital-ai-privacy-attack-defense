
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error

# Load actual hidden values
actual = pd.read_csv("results/attack_sample_input.csv")

# Load attack predictions
attack = pd.read_csv("results/inversion_predictions.csv")

# Load auxiliary training data
train = pd.read_csv("results/train.csv")

numerical_features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications"
]

categorical_feature = "A1Cresult"

print("BASELINE VS MODEL INVERSION ATTACK")
print("-----------------------------------")

# Compare numerical features
for feature in numerical_features:

    # Baseline predicts the training median
    baseline_value = train[feature].median()

    baseline_predictions = np.full(
        len(actual),
        baseline_value
    )

    baseline_mae = mean_absolute_error(
        actual[feature],
        baseline_predictions
    )

    attack_mae = mean_absolute_error(
        actual[feature],
        attack[feature]
    )

    print(f"\nFeature: {feature}")
    print(f"Baseline MAE: {baseline_mae:.4f}")
    print(f"Attack MAE:   {attack_mae:.4f}")

# Compare categorical feature
mode_value = train[categorical_feature].mode(
    dropna=True
).iloc[0]

baseline_predictions = pd.Series(
    [mode_value] * len(actual)
)

actual_a1c = (
    actual[categorical_feature]
    .fillna("MISSING")
    .astype(str)
)

attack_a1c = (
    attack[categorical_feature]
    .fillna("MISSING")
    .astype(str)
)

baseline_a1c = (
    baseline_predictions
    .fillna("MISSING")
    .astype(str)
)

baseline_accuracy = (
    actual_a1c == baseline_a1c
).mean()

attack_accuracy = (
    actual_a1c == attack_a1c
).mean()

print(f"\nFeature: {categorical_feature}")
print(f"Baseline accuracy: {baseline_accuracy:.4f}")
print(f"Attack accuracy:   {attack_accuracy:.4f}")

print("\nBaseline comparison completed!")
