
import pandas as pd

results = {
    "Feature": [
        "number_inpatient",
        "time_in_hospital",
        "num_medications",
        "A1Cresult"
    ],
    "Exact_Match_Percentage": [
        100.00,
        73.50,
        73.50,
        16.00
    ],
    "MAE": [
        0.0000,
        0.5400,
        0.6350,
        None
    ]
}

summary = pd.DataFrame(results)

summary.to_csv(
    "results/reconstruction_summary.csv",
    index=False
)

print("EXPERIMENT SUMMARY")
print("------------------")
print(summary.to_string(index=False))

print("\nSummary saved to results/reconstruction_summary.csv")

