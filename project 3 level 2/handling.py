import pandas as pd
from sklearn.ensemble import IsolationForest

# Load dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\temporal_features_creditcard.csv")

# Separate features (exclude target)
X = df.drop('Class', axis=1)

# Use Isolation Forest to detect outliers
iso_forest = IsolationForest(contamination=0.01, random_state=42)  # Assume ~1% outliers
outliers = iso_forest.fit_predict(X)

# Mark outliers
df['Outlier'] = outliers
# Outlier = -1 means an outlier, 1 means normal
df_clean = df[df['Outlier'] == 1].drop('Outlier', axis=1)

# Save cleaned dataset
output_path = r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\cleaned_creditcard.csv"
df_clean.to_csv(output_path, index=False)

print("Outliers removed and dataset saved!")
print("Original dataset shape:", df.shape)
print("Cleaned dataset shape:", df_clean.shape)
print("Preview of first 5 rows:")
print(df_clean.head())