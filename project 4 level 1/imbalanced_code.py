import pandas as pd
from sklearn.utils import resample

# Load dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 4 level 1\cleaned_dataset.csv")

# Remove missing values
df = df.dropna(subset=['clean_text','category'])

print("Original Class Distribution:")
print(df['category'].value_counts())

# Find maximum class size
max_size = df['category'].value_counts().max()

balanced_list = []

# Balance each class safely
for label in df['category'].unique():
    
    class_data = df[df['category'] == label]
    
    if len(class_data) > 0:
        class_up = resample(
            class_data,
            replace=True,
            n_samples=max_size,
            random_state=42
        )
        
        balanced_list.append(class_up)

# Combine balanced dataset
balanced_df = pd.concat(balanced_list)

print("\nBalanced Class Distribution:")
print(balanced_df['category'].value_counts())

# Save balanced dataset
balanced_df.to_csv("balanced_dataset.csv", index=False)

print("\nBalanced dataset saved successfully!")