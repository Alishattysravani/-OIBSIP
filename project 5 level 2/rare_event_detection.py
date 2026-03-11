# rare_event_detection.py

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, accuracy_score

# Load dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 5 level 2\creditcard.csv")

# Split features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Train Isolation Forest for anomaly detection
model = IsolationForest(contamination=0.002, random_state=42)

model.fit(X)

# Predict anomalies
pred = model.predict(X)

# Convert predictions
pred = [1 if x == -1 else 0 for x in pred]

# Accuracy
accuracy = accuracy_score(y, pred)

print("Model Accuracy:", accuracy)

# Classification report
print("\nClassification Report:")
print(classification_report(y, pred))