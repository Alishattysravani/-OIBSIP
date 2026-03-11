# privacy_analysis.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# -----------------------------

# Load dataset

# -----------------------------

df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 5 level 2\creditcard.csv")

# -----------------------------

# Split features and target

# -----------------------------

X = df.drop("Class", axis=1)
y = df["Class"]

# -----------------------------

# 1. Correlation with Target

# -----------------------------

corr = df.corr()["Class"].sort_values(ascending=False)

print("Top Features Correlated with Fraud:")
print(corr.head(10))

# -----------------------------

# 2. Feature Importance

# -----------------------------

model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X, y)

importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

print("\nTop Important Features:")
print(importance.head(10))

# -----------------------------

# 3. Visualization

# -----------------------------

importance.head(10).plot(kind='bar')
plt.title("Top Important Features for Fraud Detection")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.show()
