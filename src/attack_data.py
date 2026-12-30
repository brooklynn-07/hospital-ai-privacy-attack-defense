
import pandas as pd

# Load the cleaned dataset
data = pd.read_csv("results/cleaned_hospital_data.csv")

# Features available to the attacker
known_features = [
    "age",
    "race",
    "gender",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "diag_1",
    "num_lab_procedures",
    "num_procedures",
    "num_diagnoses",
    "number_outpatient",
    "number_emergency",
    "max_glu_serum",
    "insulin",
    "metformin",
    "change",
    "diabetesMed"
]

# Information the attacker tries to infer
hidden_features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications",
    "A1Cresult"
]

print("Known features:")
print(known_features)

print("\nHidden features:")
print(hidden_features)

print("\nKnown feature count:", len(known_features))
print("Hidden feature count:", len(hidden_features))

print("\nChecking hidden features in dataset:")
print(data[hidden_features].head())