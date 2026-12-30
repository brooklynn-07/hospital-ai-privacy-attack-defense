
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# Load datasets
train = pd.read_csv("results/train.csv")
val = pd.read_csv("results/validation.csv")
test = pd.read_csv("results/test.csv")

# Separate inputs and target
X_train = train.drop(columns=["readmitted"])
y_train = train["readmitted"]

X_val = val.drop(columns=["readmitted"])
y_val = val["readmitted"]

X_test = test.drop(columns=["readmitted"])
y_test = test["readmitted"]

# Identify numerical and categorical columns
numeric_cols = X_train.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_cols = X_train.select_dtypes(
    include=["object"]
).columns

# Prepare numerical data
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Prepare categorical data
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# Create machine learning pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        C=0.1
    ))
])

# Train model
model.fit(X_train, y_train)

# Validation prediction
val_predictions = model.predict(X_val)

print("Validation Accuracy:",
      accuracy_score(y_val, val_predictions))

print("Validation Macro F1:",
      f1_score(y_val, val_predictions, average="macro"))

# Test prediction
test_predictions = model.predict(X_test)

print("\nTest Accuracy:",
      accuracy_score(y_test, test_predictions))

print("Test Macro F1:",
      f1_score(y_test, test_predictions, average="macro"))
# Save the trained model
joblib.dump(model, "models/hospital_model.pkl")

print("\nModel saved successfully!")
