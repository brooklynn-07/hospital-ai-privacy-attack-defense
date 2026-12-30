
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import mean_absolute_error

# 1. Load trained model
model = joblib.load("models/hospital_model.pkl")

# 2. Load sample and defended outputs
sample = pd.read_csv("results/attack_sample_input.csv")

defended = pd.read_csv(
    "results/defended_model_outputs.csv"
)

# 3. Load auxiliary training data
train = pd.read_csv("results/train.csv")

# 4. Define hidden features
hidden_features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications",
    "A1Cresult"
]

numeric_features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications"
]

# 5. Generate candidate values
candidates = {}

for feature in hidden_features:
    values = train[feature].dropna().unique()

    if feature == "A1Cresult":
        candidates[feature] = list(values) + [np.nan]
    else:
        candidates[feature] = sorted(values)

# 6. Initialize attack input
attack_input = sample.copy()

for feature in numeric_features:
    attack_input[feature] = train[feature].median()

attack_input["A1Cresult"] = (
    train["A1Cresult"].mode(dropna=True).iloc[0]
)

target_labels = defended["predicted_class"].to_numpy()

# 7. Perform label-only reconstruction
iterations = 3

for iteration in range(iterations):

    print(f"Label-only attack iteration {iteration + 1}")

    for row_index in range(len(attack_input)):

        for feature in hidden_features:

            candidate_values = candidates[feature]

            test_rows = pd.concat(
                [attack_input.iloc[[row_index]]] * len(candidate_values),
                ignore_index=True
            )

            test_rows[feature] = candidate_values

            predicted_labels = model.predict(test_rows)

            # Keep candidates that produce the observed label
            matching_indices = np.where(
                predicted_labels == target_labels[row_index]
            )[0]

            if len(matching_indices) > 0:

                if feature in numeric_features:
                    prior_value = train[feature].median()

                    best_index = min(
                        matching_indices,
                        key=lambda i: abs(
                            candidate_values[i] - prior_value
                        )
                    )

                else:
                    mode_value = train[feature].mode(
                        dropna=True
                    ).iloc[0]

                    best_index = next(
                        (
                            i for i in matching_indices
                            if pd.isna(candidate_values[i])
                            and pd.isna(mode_value)
                            or candidate_values[i] == mode_value
                        ),
                        matching_indices[0]
                    )

            else:
                best_index = 0

            attack_input.loc[row_index, feature] = (
                candidate_values[best_index]
            )

# 8. Save reconstructed features
predictions = attack_input[hidden_features].copy()

predictions.to_csv(
    "results/label_only_predictions.csv",
    index=False
)

# 9. Evaluate numerical reconstruction
actual = sample[hidden_features]

print("\nLABEL-ONLY ATTACK RESULTS")
print("-------------------------")

for feature in numeric_features:

    mae = mean_absolute_error(
        actual[feature],
        predictions[feature]
    )

    print(f"{feature} MAE: {mae:.4f}")

# 10. Evaluate categorical reconstruction
actual_a1c = (
    actual["A1Cresult"].fillna("MISSING").astype(str)
)

predicted_a1c = (
    predictions["A1Cresult"].fillna("MISSING").astype(str)
)

accuracy = (actual_a1c == predicted_a1c).mean()

print(f"A1Cresult accuracy: {accuracy:.4f}")

print("\nFirst five reconstructed records:")
print(predictions.head())

print("\nLabel-only attack completed!")
