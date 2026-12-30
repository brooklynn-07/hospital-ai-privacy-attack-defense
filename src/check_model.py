
import joblib

# Load the saved model
model = joblib.load("models/hospital_model.pkl")

print("Model loaded successfully!")

# Display model structure
print("\nModel steps:")
print(model.named_steps)

# Display classifier information
print("\nClassifier:")
print(model.named_steps["classifier"])
# Extract classifier parameters
classifier = model.named_steps["classifier"]

print("\nModel weights shape:", classifier.coef_.shape)

print("\nModel intercepts:")
print(classifier.intercept_)

print("\nModel classes:")
print(classifier.classes_)

