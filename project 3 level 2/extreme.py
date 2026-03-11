# Import libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load balanced dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\balanced_creditcard_train.csv")

print("CSV loaded successfully!")
print("Dataset shape:", df.shape)

# Apply scaling to 'Amount' and 'Time' columns
scaler = StandardScaler()
df[['Amount', 'Time']] = scaler.fit_transform(df[['Amount', 'Time']])

# Save the scaled dataset
df.to_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\scaled_creditcard.csv", index=False)

print("Extreme variance handled: 'Amount' and 'Time' scaled.")
print("Scaled dataset saved at: C:\\Users\\Sravani\\OneDrive\\Desktop\\Data Analytics\\project 3 level 2\\scaled_creditcard.csv")