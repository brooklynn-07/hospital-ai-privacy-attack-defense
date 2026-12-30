
import pandas as pd

# Load the training data and attack sample
train = pd.read_csv("results/train.csv")
sample = pd.read_csv("results/attack_sample_input.csv")
predictions = pd.read_csv("results/inversion_predictions.csv")

features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications",
    "A1Cresult"
]

for feature in features:

    print("\n" + "=" * 50)
    print("FEATURE:", feature)
    print("=" * 50)

    print("\nTraining data distribution:")
    print(train[feature].value_counts(dropna=False).head(10))

    print("\nActual attack sample distribution:")
    print(sample[feature].value_counts(dropna=False))

    print("\nReconstructed values distribution:")
    print(predictions[feature].value_counts(dropna=False))

    print("\nNumber of unique actual values:",
          sample[feature].nunique(dropna=False))

    print("Number of unique reconstructed values:",
          predictions[feature].nunique(dropna=False))

print("\nHidden feature distribution check completed!")
