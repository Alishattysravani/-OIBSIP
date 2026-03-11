import pandas as pd
import re

# Load dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 4 level 1\Twitter_Data.csv")

# Show first rows
print(df.head())

# Remove missing values
df = df.dropna(subset=['clean_text', 'category'])

# Function to clean text
def clean_text(text):
    
    # convert to lowercase
    text = text.lower()
    
    # remove urls
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    
    # remove emojis and special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Apply cleaning function
df['clean_text'] = df['clean_text'].apply(clean_text)

# Check cleaned data
print(df.head())

# Check dataset size
print("Dataset size after cleaning:", df.shape)

# Save cleaned dataset
df.to_csv("cleaned_dataset.csv", index=False)
