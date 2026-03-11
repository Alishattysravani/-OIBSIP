import pandas as pd

# Load the scaled dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\scaled_creditcard.csv")

# Create time-based features
# 'Time' is in seconds since first transaction
df['Hour'] = (df['Time'] // 3600) % 24  # Hour of day (0-23)
df['Day'] = (df['Time'] // (3600*24))  # Day number since first transaction

# Count transactions per hour
transactions_per_hour = df.groupby('Hour')['Class'].count().reset_index()
transactions_per_hour.rename(columns={'Class':'Transactions'}, inplace=True)

# Count fraudulent transactions per hour
frauds_per_hour = df[df['Class']==1].groupby('Hour')['Class'].count().reset_index()
frauds_per_hour.rename(columns={'Class':'Fraud_Transactions'}, inplace=True)

# Merge with main dataframe (optional for ML)
df = df.merge(transactions_per_hour, on='Hour', how='left')
df = df.merge(frauds_per_hour, on='Hour', how='left')
df['Fraud_Transactions'].fillna(0, inplace=True)  # Fill hours with no fraud

# Save updated dataset
output_path = r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\temporal_features_creditcard.csv"
df.to_csv(output_path, index=False)

print("Temporal features added and saved!")
print("Dataset shape:", df.shape)
print("Columns added: Hour, Day, Transactions, Fraud_Transactions")
print("Preview of first 5 rows:")
print(df[['Time', 'Hour', 'Day', 'Transactions', 'Fraud_Transactions', 'Class']].head())