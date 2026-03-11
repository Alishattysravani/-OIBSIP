# model_retraining.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 5 level 2\creditcard.csv")

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)

# -----------------------------
# Features and Target
# -----------------------------
X = df.drop("Class", axis=1)
y = df["Class"]

# -----------------------------
# Initial Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# Train Initial Model
# -----------------------------
print("\nTraining Initial Model...")

model = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

print("Initial Model Training Completed")

# -----------------------------
# Evaluate Initial Model
# -----------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\nInitial Model Accuracy:", round(accuracy,4))

# -----------------------------
# Simulate New Incoming Data
# -----------------------------
print("\nSimulating New Transaction Data...")

new_data = df.sample(1000, random_state=1)

X_new = new_data.drop("Class", axis=1)
y_new = new_data["Class"]

# -----------------------------
# Retrain Model with New Data
# -----------------------------
print("Retraining Model with New Data...")

X_updated = pd.concat([X_train, X_new])
y_updated = pd.concat([y_train, y_new])

model.fit(X_updated, y_updated)

print("Model Retraining Completed")

# -----------------------------
# Evaluate Updated Model
# -----------------------------
y_pred_updated = model.predict(X_test)
accuracy_updated = accuracy_score(y_test, y_pred_updated)

print("\nUpdated Model Accuracy:", round(accuracy_updated,4))