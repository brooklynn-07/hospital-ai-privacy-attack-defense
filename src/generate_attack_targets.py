
import pandas as pd
import joblib

# Load trained hospital model
model = joblib.load("models/hospital_model.pkl")

# Load complete model input
data = pd.read_csv("results/inversion_model_input.csv")

# Select a sample for the initial attack experiment
sample = data.sample(
    n=200,
    random_state=42
).reset_index(drop=True)

# Generate prediction probabilities
probabilities = model.predict_proba(sample)

# Convert probabilities into a DataFrame
probability_data = pd.DataFrame(
    probabilities,
    columns=[
        f"probability_{class_name}"
        for class_name in model.classes_
    ]
)

# Save the model outputs
probability_data.to_csv(
    "results/attack_target_probabilities.csv",
    index=False
)

# Save the corresponding input records
sample.to_csv(
    "results/attack_sample_input.csv",
    index=False
)

print("Attack target generation completed!")

print("Number of attack samples:", len(sample))
print("Number of output classes:", len(model.classes_))

print("\nPrediction probability shape:", probabilities.shape)

print("\nFirst five prediction outputs:")
print(probability_data.head())

print("\nSaved files:")
print("- results/attack_target_probabilities.csv")
print("- results/attack_sample_input.csv")
