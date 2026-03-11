import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\scaled_creditcard.csv")

print("Dataset loaded!")
print("Dataset shape:", df.shape)

# Create bins for transaction amount
df['Amount_Bin'] = pd.cut(df['Amount'], bins=10)

# Count transactions in each bin
amount_distribution = df.groupby('Amount_Bin')['Class'].count()

print("\nTransaction distribution by amount:")
print(amount_distribution)

# Visualization
amount_distribution.plot(kind='bar')
plt.title("Transaction Distribution by Amount Range")
plt.xlabel("Amount Range")
plt.ylabel("Number of Transactions")
plt.show()