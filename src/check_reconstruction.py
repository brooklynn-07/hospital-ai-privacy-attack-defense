
import pandas as pd

actual = pd.read_csv("results/attack_sample_input.csv")
predicted = pd.read_csv("results/inversion_predictions.csv")

features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications",
    "A1Cresult"
]

comparison = pd.DataFrame()

for feature in features:
    comparison[f"actual_{feature}"] = actual[feature]
    comparison[f"predicted_{feature}"] = predicted[feature]

print("ACTUAL VS RECONSTRUCTED VALUES")
print("--------------------------------")

print(comparison.head(20).to_string(index=False))

print("\nReconstruction check completed!")
