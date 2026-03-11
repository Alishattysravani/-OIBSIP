# imbalance_handling.py

import pandas as pd
(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 5 level 2\creditcard.csv")

from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

# Load dataset
df = pd.read_csv
# Split features and target
X = df.drop("Class", axis=1)
y = df["Class"]

print("Original Dataset Shape:")
print(y.value_counts())

# -------------------------------
# 1️⃣ SMOTE Technique
# -------------------------------
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X, y)

print("\nAfter SMOTE:")
print(pd.Series(y_smote).value_counts())

# -------------------------------
# 2️⃣ Random Oversampling
# -------------------------------
ros = RandomOverSampler(random_state=42)
X_over, y_over = ros.fit_resample(X, y)

print("\nAfter Random Oversampling:")
print(pd.Series(y_over).value_counts())

# -------------------------------
# 3️⃣ Random Undersampling
# -------------------------------
rus = RandomUnderSampler(random_state=42)
X_under, y_under = rus.fit_resample(X, y)

print("\nAfter Random Undersampling:")
print(pd.Series(y_under).value_counts())