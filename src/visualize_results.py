
import pandas as pd
import matplotlib.pyplot as plt

# Load comparison results
data = pd.read_csv("results/attack_comparison.csv")

# Create results folder if needed
import os
os.makedirs("results/plots", exist_ok=True)

# Separate numerical and categorical results
numerical = data[data["Feature"] != "A1Cresult"]
categorical = data[data["Feature"] == "A1Cresult"]

# 1. Numerical feature comparison
numerical = numerical.set_index("Feature")

numerical.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Comparison of Model Inversion Attacks")
plt.ylabel("Mean Absolute Error (MAE)")
plt.xlabel("Hidden Features")
plt.xticks(rotation=0)
plt.legend(title="Attack Method")
plt.tight_layout()

plt.savefig(
    "results/plots/numerical_attack_comparison.png"
)

plt.close()

# 2. A1C categorical accuracy comparison
categorical_values = categorical.iloc[0]

methods = [
    "Baseline",
    "Probability Attack",
    "Label-only Attack"
]

accuracies = [
    categorical_values["Baseline"],
    categorical_values["Probability Attack"],
    categorical_values["Label-only Attack"]
]

plt.figure(figsize=(8, 5))

plt.bar(methods, accuracies)

plt.title("A1Cresult Reconstruction Accuracy")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.tight_layout()

plt.savefig(
    "results/plots/a1c_accuracy_comparison.png"
)

plt.close()

print("Graphs generated successfully!")

print("Saved graphs:")
print("- results/plots/numerical_attack_comparison.png")
print("- results/plots/a1c_accuracy_comparison.png")
