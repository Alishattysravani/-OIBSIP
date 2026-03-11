import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\scaled_creditcard.csv")

print("Dataset Loaded Successfully")
print("Original Dataset Shape:", df.shape)

# ------------------------------
# Handling Outliers using IQR
# ------------------------------

Q1 = df.quantile(0.25)
Q3 = df.quantile(0.75)
IQR = Q3 - Q1

# Remove outliers
df_clean = df[~((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))).any(axis=1)]

print("Dataset Shape After Removing Outliers:", df_clean.shape)

# ------------------------------
# Split Features and Target
# ------------------------------

X = df_clean.drop("Class", axis=1)
y = df_clean["Class"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Model...")

# Random Forest Model
model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)

model.fit(X_train, y_train)

print("Model Training Completed")

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)