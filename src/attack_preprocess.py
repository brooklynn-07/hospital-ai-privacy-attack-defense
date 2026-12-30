
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# 1. Load cleaned dataset
data = pd.read_csv("results/cleaned_hospital_data.csv")

# 2. Features available to the attacker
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
    "number_diagnoses",
    "number_outpatient",
    "number_emergency",
    "max_glu_serum",
    "insulin",
    "metformin",
    "change",
    "diabetesMed"
]

# 3. Hidden features the attacker wants to recover
hidden_features = [
    "number_inpatient",
    "time_in_hospital",
    "num_medications",
    "A1Cresult"
]

# 4. Separate known and hidden features
X_known = data[known_features]
Y_hidden = data[hidden_features]

# 5. Identify numerical and categorical columns
numeric_cols = X_known.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_cols = X_known.select_dtypes(
    include=["object", "str"]
).columns

# 6. Numerical preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 7. Categorical preprocessing
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 8. Create the preprocessing pipeline
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# 9. Transform known features
X_processed = preprocessor.fit_transform(X_known)

# 10. Save the preprocessing object
joblib.dump(
    preprocessor,
    "models/attack_preprocessor.pkl"
)

# 11. Save processed known features
np.save(
    "results/attack_known_features.npy",
    X_processed
)

# 12. Save actual hidden feature values
Y_hidden.to_csv(
    "results/attack_hidden_features.csv",
    index=False
)

# 13. Display results
print("Attack preprocessing completed!")
print("Known feature shape:", X_processed.shape)
print("Hidden feature shape:", Y_hidden.shape)

print("\nSaved files:")
print("- models/attack_preprocessor.pkl")
print("- results/attack_known_features.npy")
print("- results/attack_hidden_features.csv")

print("\nAttack datasets saved successfully!")
