# model_evaluation.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# -------------------------
# Load Dataset
# -------------------------
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 5 level 2\creditcard.csv")


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# -------------------------
# Load Dataset
# -------------------------
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 5 level 2\creditcard.csv")


print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)

# -------------------------
# Features and Target
# -------------------------
X = df.drop("Class", axis=1)
y = df["Class"]

# -------------------------
# Train-Test Split
# -------------------------
print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------
# Train Model (faster)
# -------------------------
print("Training Model...")

model = RandomForestClassifier(
    n_estimators=20,     # reduced trees for faster training
    random_state=42,
    n_jobs=-1            # use all CPU cores
)

model.fit(X_train, y_train)

print("Model Training Completed")

# -------------------------
# Predictions
# -------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

# -------------------------
# Evaluation Metrics
# -------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_prob)

print("\nModel Evaluation Metrics")
print("--------------------------")
print("Accuracy :", round(accuracy,4))
print("Precision :", round(precision,4))
print("Recall :", round(recall,4))
print("F1 Score :", round(f1,4))
print("ROC-AUC :", round(roc,4))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# -------------------------
# Load Dataset
# -------------------------
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 5 level 2\creditcard.csv")

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)

# -------------------------
# Features and Target
# -------------------------
X = df.drop("Class", axis=1)
y = df["Class"]

# -------------------------
# Train-Test Split
# -------------------------
print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------
# Train Model (faster)
# -------------------------
print("Training Model...")

model = RandomForestClassifier(
    n_estimators=20,     # reduced trees for faster training
    random_state=42,
    n_jobs=-1            # use all CPU cores
)

model.fit(X_train, y_train)

print("Model Training Completed")

# -------------------------
# Predictions
# -------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

# -------------------------
# Evaluation Metrics
# -------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_prob)

print("\nModel Evaluation Metrics")
print("--------------------------")
print("Accuracy :", round(accuracy,4))
print("Precision :", round(precision,4))
print("Recall :", round(recall,4))
print("F1 Score :", round(f1,4))
print("ROC-AUC :", round(roc,4))

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)

# -------------------------
# Features and Target
# -------------------------
X = df.drop("Class", axis=1)
y = df["Class"]

# -------------------------
# Train-Test Split
# -------------------------
print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------
# Train Model (faster)
# -------------------------
print("Training Model...")

model = RandomForestClassifier(
    n_estimators=20,     # reduced trees for faster training
    random_state=42,
    n_jobs=-1            # use all CPU cores
)

model.fit(X_train, y_train)

print("Model Training Completed")

# -------------------------
# Predictions
# -------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

# -------------------------
# Evaluation Metrics
# -------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_prob)

print("\nModel Evaluation Metrics")
print("--------------------------")
print("Accuracy :", round(accuracy,4))
print("Precision :", round(precision,4))
print("Recall :", round(recall,4))
print("F1 Score :", round(f1,4))
print("ROC-AUC :", round(roc,4))