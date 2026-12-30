
import pandas as pd
import numpy as np

# Load actual values and both attack predictions
actual = pd.read_csv("results/attack_sample_input.csv")

probability_attack = pd.read_csv(
    "results/inversion_predictions.csv"
)

label_attack = pd.read_csv(
    "results/label_only_predictions.csv"
)

train = pd.read_csv("results/train.csv")

numerical_features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications"
]

categorical_feature = "A1Cresult"

results = []

# Compare numerical features
for feature in numerical_features:

    actual_values = actual[feature]

    baseline_value = train[feature].median()

    baseline_mae = np.mean(
        np.abs(actual_values - baseline_value)
    )

    probability_mae = np.mean(
        np.abs(actual_values - probability_attack[feature])
    )

    label_mae = np.mean(
        np.abs(actual_values - label_attack[feature])
    )

    results.append({
        "Feature": feature,
        "Baseline": round(baseline_mae, 4),
        "Probability Attack": round(probability_mae, 4),
        "Label-only Attack": round(label_mae, 4)
    })

# Compare categorical feature
actual_a1c = (
    actual[categorical_feature]
    .fillna("MISSING")
    .astype(str)
)

baseline_value = (
    train[categorical_feature]
    .mode(dropna=True)
    .iloc[0]
)

probability_a1c = (
    probability_attack[categorical_feature]
    .fillna("MISSING")
    .astype(str)
)

label_a1c = (
    label_attack[categorical_feature]
    .fillna("MISSING")
    .astype(str)
)

baseline_accuracy = (
    actual_a1c == str(baseline_value)
).mean()

probability_accuracy = (
    actual_a1c == probability_a1c
).mean()

label_accuracy = (
    actual_a1c == label_a1c
).mean()

results.append({
    "Feature": categorical_feature,
    "Baseline": round(baseline_accuracy, 4),
    "Probability Attack": round(probability_accuracy, 4),
    "Label-only Attack": round(label_accuracy, 4)
})

# Display comparison
comparison = pd.DataFrame(results)

print("\nFINAL ATTACK COMPARISON")
print("-----------------------")
print(comparison.to_string(index=False))

# Save comparison
comparison.to_csv(
    "results/attack_comparison.csv",
    index=False
)

print("\nComparison saved to results/attack_comparison.csv")
