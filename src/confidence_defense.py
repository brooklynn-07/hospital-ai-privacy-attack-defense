
import pandas as pd
import joblib

# 1. Load trained hospital model
model = joblib.load("models/hospital_model.pkl")

# 2. Load attack samples
sample = pd.read_csv("results/attack_sample_input.csv")

# 3. Generate original probabilities
probabilities = model.predict_proba(sample)

# 4. Generate predicted class labels
predictions = model.predict(sample)

# 5. Create probability output
probability_data = pd.DataFrame(
    probabilities,
    columns=[
        f"probability_{class_name}"
        for class_name in model.classes_
    ]
)

# 6. Create defended output
defended_data = pd.DataFrame({
    "predicted_class": predictions
})

# 7. Save original and defended outputs
probability_data.to_csv(
    "results/original_model_outputs.csv",
    index=False
)

defended_data.to_csv(
    "results/defended_model_outputs.csv",
    index=False
)

# 8. Display comparison
print("CONFIDENCE MASKING DEFENSE")
print("--------------------------")

print("\nOriginal model output:")
print(probability_data.head())

print("\nDefended model output:")
print(defended_data.head())

print("\nOriginal output columns:", len(probability_data.columns))
print("Defended output columns:", len(defended_data.columns))

print("\nConfidence masking completed!")
print("Saved: results/original_model_outputs.csv")
print("Saved: results/defended_model_outputs.csv")
