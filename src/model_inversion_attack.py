
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import mean_absolute_error

# 1. Load trained model
model = joblib.load("models/hospital_model.pkl")

# 2. Load attack samples and observed probabilities
sample = pd.read_csv("results/attack_sample_input.csv")
target_probabilities = pd.read_csv(
    "results/attack_target_probabilities.csv"
)

# 3. Load auxiliary training data
auxiliary_data = pd.read_csv("results/train.csv")

# 4. Define hidden features
hidden_features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications",
    "A1Cresult"
]

# 5. Generate candidate values
candidates = {}

for feature in hidden_features:
    values = auxiliary_data[feature].dropna().unique()

    if feature == "A1Cresult":
        candidates[feature] = list(values) + [np.nan]
    else:
        candidates[feature] = sorted(values)

# 6. Initialize attack input
attack_input = sample.copy()

for feature in [
    "number_inpatient",
    "time_in_hospital",
    "num_medications"
]:
    attack_input[feature] = auxiliary_data[feature].median()

attack_input["A1Cresult"] = (
    auxiliary_data["A1Cresult"].mode(dropna=True).iloc[0]
)

target = target_probabilities.to_numpy()

# 7. Perform model inversion
iterations = 3

for iteration in range(iterations):

    print(f"\nAttack iteration {iteration + 1}")

    for row_index in range(len(attack_input)):

        for feature in hidden_features:

            candidate_values = candidates[feature]

            test_rows = pd.concat(
                [attack_input.iloc[[row_index]]] * len(candidate_values),
                ignore_index=True
            )

            test_rows[feature] = candidate_values

            predicted_probabilities = model.predict_proba(test_rows)

            errors = np.mean(
                (predicted_probabilities - target[row_index]) ** 2,
                axis=1
            )

            best_index = np.argmin(errors)

            attack_input.loc[row_index, feature] = (
                candidate_values[best_index]
            )

# 8. Save reconstructed features
predictions = attack_input[hidden_features].copy()

predictions.to_csv(
    "results/inversion_predictions.csv",
    index=False
)

# 9. Evaluate numerical reconstruction
actual = sample[hidden_features]

print("\nMODEL INVERSION ATTACK RESULTS")
print("--------------------------------")

for feature in [
    "number_inpatient",
    "time_in_hospital",
    "num_medications"
]:
    mae = mean_absolute_error(
        actual[feature],
        predictions[feature]
    )

    print(f"{feature} MAE: {mae:.4f}")

# 10. Evaluate categorical reconstruction
actual_a1c = actual["A1Cresult"].fillna("MISSING").astype(str)
predicted_a1c = predictions["A1Cresult"].fillna("MISSING").astype(str)

a1c_accuracy = (actual_a1c == predicted_a1c).mean()

print(f"A1Cresult reconstruction accuracy: {a1c_accuracy:.4f}")

print("\nFirst five reconstructed records:")
print(predictions.head())

print("\nAttack predictions saved successfully!")
