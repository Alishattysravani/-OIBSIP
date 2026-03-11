import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load cleaned dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 4 level 1\cleaned_dataset.csv")

# Remove missing values
df = df.dropna(subset=['clean_text','category'])

# Convert to string
df['clean_text'] = df['clean_text'].astype(str)

# Input and target
X = df['clean_text']
y = df['category']

print("Dataset Loaded")
print(df.head())

# TF-IDF with N-grams
tfidf = TfidfVectorizer(
    max_features=5000,     # limit features
    ngram_range=(1,2)      # use unigram + bigram
)

X_features = tfidf.fit_transform(X)

print("\nFeature Matrix Shape:", X_features.shape)

# Show some feature names
features = tfidf.get_feature_names_out()

print("\nSample Features:")
print(features[:20])