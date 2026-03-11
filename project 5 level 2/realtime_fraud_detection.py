import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 5 level 2\creditcard.csv")

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)

# Features and Target
X = df.drop("Class", axis=1)
y = df["Class"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Model...")

# Train model
model = RandomForestClassifier(
    n_estimators=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model Training Completed\n")

# Real-Time Fraud Detection Simulation
print("Real-Time Fraud Detection Simulation")
print("------------------------------------")

for i in range(10):

    transaction = X_test.iloc[[i]]   # keeps column names

    prediction = model.predict(transaction)[0]

    if prediction == 1:
        print(f"Transaction {i+1}: Fraud Detected 🚨")
    else:
        print(f"Transaction {i+1}: Normal Transaction")

    time.sleep(0.5)