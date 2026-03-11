# large_dataset_handling.py

import pandas as pd
import time

start = time.time()

# Load dataset using optimized data types
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 5 level 2\creditcard.csv", dtype="float32")

print("Dataset Loaded Successfully")
print("Shape of Dataset:", df.shape)

# Memory usage
print("\nMemory Usage (MB):")
print(df.memory_usage(deep=True).sum() / 1024**2)

# Example: Process dataset in chunks
chunk_size = 50000
fraud_count = 0
total_rows = 0

for chunk in pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 5 level 2\creditcard.csv", chunksize=chunk_size):
    fraud_count += chunk["Class"].sum()
    total_rows += len(chunk)

print("\nTotal Transactions:", total_rows)
print("Total Fraud Transactions:", fraud_count)

end = time.time()
print("\nProcessing Time:", round(end - start, 2), "seconds")