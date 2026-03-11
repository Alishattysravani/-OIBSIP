import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

print("Starting program...")

# Load dataset
path = r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\scaled_creditcard.csv"
print("Loading dataset...")

df = pd.read_csv(path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Split features and target
print("Splitting features and target...")
X = df.drop("Class", axis=1)
y = df["Class"]

# Train-test split
print("Performing train-test split...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
print("Training Random Forest model...")
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

print("Model trained successfully!")

# Simulate new transaction
print("Predicting new transaction...")
new_transaction = X_test.iloc[[0]]

prediction = model.predict(new_transaction)

if prediction[0] == 1:
    print("⚠ Fraudulent Transaction Detected!")
else:
    print("✅ Legitimate Transaction")