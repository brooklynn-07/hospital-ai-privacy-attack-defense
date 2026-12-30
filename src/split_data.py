
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Load cleaned dataset
data = pd.read_csv("results/cleaned_hospital_data.csv")

# Separate features and target
X = data.drop(columns=["readmitted"])
y = data["readmitted"]

# Patient IDs are used only for grouping
groups = data["patient_nbr"]

# First split: 85% remaining, 15% test
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_val_idx, test_idx = next(
    split1.split(X, y, groups)
)

# Separate remaining data
X_train_val = X.iloc[train_val_idx]
y_train_val = y.iloc[train_val_idx]
groups_train_val = groups.iloc[train_val_idx]

# Second split: approximately 15% validation
split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.17647,
    random_state=42
)

train_idx, val_idx = next(
    split2.split(
        X_train_val,
        y_train_val,
        groups_train_val
    )
)

# Create final datasets
train_data = data.iloc[train_val_idx].iloc[train_idx]
val_data = data.iloc[train_val_idx].iloc[val_idx]
test_data = data.iloc[test_idx]

# Remove patient ID from model features
train_data = train_data.drop(columns=["patient_nbr"])
val_data = val_data.drop(columns=["patient_nbr"])
test_data = test_data.drop(columns=["patient_nbr"])

# Save datasets
train_data.to_csv("results/train.csv", index=False)
val_data.to_csv("results/validation.csv", index=False)
test_data.to_csv("results/test.csv", index=False)

print("Data splitting completed!")
print("Training:", train_data.shape)
print("Validation:", val_data.shape)
print("Testing:", test_data.shape)
