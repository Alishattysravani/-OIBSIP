import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer

# -------------------------
# Load Dataset
# -------------------------
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 4 level 1\cleaned_dataset.csv")

print("Dataset Loaded Successfully")
print(df.head())

# -------------------------
# Remove Missing Values
# -------------------------
df = df.dropna(subset=['clean_text', 'category'])

# Convert to string
df['clean_text'] = df['clean_text'].astype(str)

# -------------------------
# Slang Dictionary
# -------------------------
slang_dict = {
    "lol": "laugh",
    "omg": "oh my god",
    "lit": "amazing",
    "idk": "i do not know",
    "btw": "by the way",
    "brb": "be right back",
    "tbh": "to be honest"
}

# Simple stopword list
stop_words = [
    "is","am","are","the","a","an","and","or","was","were","be",
    "to","of","in","on","for","with","this","that","it"
]

# -------------------------
# Text Cleaning Function
# -------------------------
def preprocess_text(text):

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove punctuation
    text = re.sub(r"[^\w\s]", "", text)

    # Replace slang
    words = text.split()
    words = [slang_dict.get(word, word) for word in words]

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    return " ".join(words)


# -------------------------
# Apply Cleaning
# -------------------------
df['clean_text'] = df['clean_text'].apply(preprocess_text)

print("\nCleaned Data:")
print(df.head())

# Save cleaned dataset
df.to_csv("cleaned_dataset.csv", index=False)

# -------------------------
# Feature Extraction (TF-IDF)
# -------------------------
print("\nStarting Feature Extraction...")

X = df['clean_text']
y = df['category']

tfidf = TfidfVectorizer(max_features=5000)

X_features = tfidf.fit_transform(X)

print("Feature Matrix Shape:", X_features.shape)

print("\nFeature Extraction Completed Successfully!")