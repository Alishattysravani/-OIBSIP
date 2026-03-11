import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 5 level 2\creditcard.csv")

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)

# Use smaller sample for faster processing
df = df.sample(50000, random_state=42)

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

print("\nTraining Model...")

# Train Model
model = RandomForestClassifier(
    n_estimators=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model Training Completed")

# Training Accuracy
train_pred = model.predict(X_train)
train_accuracy = accuracy_score(y_train, train_pred)

print("\nTraining Accuracy:", round(train_accuracy,4))

# Test Accuracy
test_pred = model.predict(X_test)
test_accuracy = accuracy_score(y_test, test_pred)

print("Test Accuracy:", round(test_accuracy,4))

# Cross Validation
print("\nPerforming Cross Validation...")

cv_scores = cross_val_score(model, X, y, cv=3)

print("Cross Validation Scores:", cv_scores)
print("Average CV Score:", round(cv_scores.mean(),4))