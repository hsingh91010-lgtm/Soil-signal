import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
data = pd.read_csv("dataset/crop_data.csv")

X = data.drop("label", axis=1)
y = data["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Train Random Forest
print("Training Random Forest model...")

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    max_features="sqrt",
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model
os.makedirs("model", exist_ok=True)

joblib.dump(
    {"model": model, "features": list(X.columns)},
    "model/crop_model.pkl"
)

# Save metrics
with open("model/metrics.json", "w") as f:
    json.dump({
        "accuracy": float(accuracy),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "crop_categories": int(y.nunique())
    }, f, indent=4)

# Confusion matrix
cm = confusion_matrix(y_test, predictions, labels=model.classes_)

plt.figure(figsize=(14, 12))
plt.imshow(cm, cmap="Greens")
plt.title("Crop Prediction Confusion Matrix")
plt.colorbar()
plt.xticks(range(len(model.classes_)), model.classes_, rotation=90)
plt.yticks(range(len(model.classes_)), model.classes_)
plt.xlabel("Predicted Crop")
plt.ylabel("Actual Crop")
plt.tight_layout()
plt.savefig("model/confusion_matrix.png")
plt.close()

print("\nModel saved successfully!")
