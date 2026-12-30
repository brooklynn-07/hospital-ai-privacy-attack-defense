
import joblib

# Load the trained hospital model
model = joblib.load("models/hospital_model.pkl")

# All features used by the trained model
model_features = list(model.feature_names_in_)

# Features available to the attacker
known_features = [
    "age", "race", "gender",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "diag_1",
    "num_lab_procedures",
    "num_procedures",
    "number_diagnoses",
    "number_outpatient",
    "number_emergency",
    "max_glu_serum",
    "insulin",
    "metformin",
    "change",
    "diabetesMed"
]

# Features the attacker wants to recover
hidden_features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications",
    "A1Cresult"
]

# Find features not yet classified
unclassified_features = [
    feature for feature in model_features
    if feature not in known_features
    and feature not in hidden_features
]

print("Total model features:", len(model_features))
print("Known features:", len(known_features))
print("Hidden features:", len(hidden_features))
print("Unclassified features:", len(unclassified_features))

print("\nUnclassified features:")
for feature in unclassified_features:
    print("-", feature)

print("\nFeature audit completed!")
