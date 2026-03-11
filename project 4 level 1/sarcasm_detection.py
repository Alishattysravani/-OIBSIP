import pandas as pd

# Load dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 4 level 1\cleaned_dataset.csv")

# Convert text column to string
df['clean_text'] = df['clean_text'].astype(str)

# Positive words
positive_words = ["great", "amazing", "awesome", "fantastic", "wonderful"]

# Negative situation words
negative_words = ["died", "broken", "problem", "issue", "again", "fail"]

# Function to detect sarcasm
def detect_sarcasm(text):

    text = text.lower()
    
    pos = any(word in text for word in positive_words)
    neg = any(word in text for word in negative_words)

    if pos and neg:
        return "sarcasm"
    else:
        return "not_sarcasm"

# Apply sarcasm detection
df["sarcasm_flag"] = df["clean_text"].apply(detect_sarcasm)

# Show results
print(df[['clean_text','sarcasm_flag']].head())