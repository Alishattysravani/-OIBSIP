import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (only needed the first time)
nltk.download('stopwords')

# Load dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 4 level 1\cleaned_dataset.csv")

print("Original Data:")
print(df.head())

# Remove rows with missing values
df = df.dropna(subset=['clean_text', 'category'])

# Load stopwords
stop_words = set(stopwords.words('english'))

# Slang dictionary
slang_dict = {
    "lol": "laugh",
    "omg": "oh my god",
    "lit": "amazing",
    "idk": "i do not know",
    "btw": "by the way",
    "brb": "be right back",
    "smh": "shaking my head",
    "tbh": "to be honest"
}

# Text preprocessing function
def preprocess_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove punctuation and special characters
    text = re.sub(r'[^\w\s]', '', text)

    # Replace slang words
    words = text.split()
    words = [slang_dict.get(word, word) for word in words]

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    # Join words again
    text = " ".join(words)

    return text


# Apply preprocessing
df['clean_text'] = df['clean_text'].apply(preprocess_text)

print("\nCleaned Data:")
print(df.head())

# Save cleaned dataset
df.to_csv("cleaned_dataset.csv", index=False)

print("\nCleaned dataset saved successfully!")