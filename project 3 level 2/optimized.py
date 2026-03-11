import pandas as pd

# File path
file_path = r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 3 level 2\creditcard.csv"

# Define optimized data types
dtype_dict = {
    'Class': 'int8',
    'Time': 'float32',
    'Amount': 'float32'
}

# Read dataset in chunks
chunk_size = 50000
chunks = []

for chunk in pd.read_csv(file_path, chunksize=chunk_size, dtype=dtype_dict):
    chunks.append(chunk)

# Combine chunks
df = pd.concat(chunks, ignore_index=True)

print("Dataset loaded using chunking!")
print("Dataset shape:", df.shape)
print("\nMemory usage:")
print(df.memory_usage(deep=True))