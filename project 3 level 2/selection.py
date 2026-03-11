# Import libraries
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\creditcard.csv")

print("Dataset Loaded Successfully")
print("Shape:", df.shape)

# Separate features and target
X = df.drop(columns=['Class'])
y = df['Class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training data shape:", X_train.shape)

# Train Random Forest model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Get feature importance
importances = rf.feature_importances_
feature_names = X.columns

feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

# Sort by importance
feature_importance_df = feature_importance_df.sort_values(
    by="Importance", ascending=False
)

# Display top 10 features
print("\nTop 10 Important Features:")
print(feature_importance_df.head(10))

# Plot top 10 features
top10 = feature_importance_df.head(10)

plt.figure(figsize=(10,5))
plt.bar(top10["Feature"], top10["Importance"])
plt.xticks(rotation=45)
plt.title("Top 10 Feature Importance (Random Forest)")
plt.tight_layout()
plt.show()

# Select top 10 features
top_features = top10["Feature"].tolist()

X_train_top = X_train[top_features]
X_test_top = X_test[top_features]

# Combine with target variable safely
selected_features_train = X_train_top.copy()
selected_features_train["Class"] = y_train.values

# Save to CSV
selected_features_train.to_csv(
    r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\selected_features_train.csv",
    index=False
)

print("\nSelected features dataset saved successfully!")