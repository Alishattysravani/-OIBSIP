# Import required libraries
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------
# Step 1: Load Dataset
# -------------------------------
data = {
    "text": [
        "I love this product",
        "This is the worst item",
        "Very good quality",
        "Not satisfied with the service",
        "Amazing experience",
        "Terrible customer support",
        "I am very happy",
        "I hate this product",
        "Excellent work",
        "Bad quality",
        "Great service and friendly staff",
        "Very disappointing experience",
        "Best purchase ever",
        "Worst product I bought",
        "Highly recommended item",
        "Not good at all"
    ],

    "sentiment": [
        "positive","negative","positive","negative","positive",
        "negative","positive","negative","positive","negative",
        "positive","negative","positive","negative","positive","negative"
    ]
}

df = pd.DataFrame(data)

# -------------------------------
# Step 2: Text Preprocessing
# -------------------------------
def clean_text(text):
    text = text.lower()                     # convert to lowercase
    text = re.sub(r'[^a-zA-Z\s]', '', text) # remove punctuation
    return text

df["clean_text"] = df["text"].apply(clean_text)

# -------------------------------
# Step 3: Feature Extraction
# -------------------------------
vectorizer = TfidfVectorizer(stop_words='english')

X = vectorizer.fit_transform(df["clean_text"])
y = df["sentiment"]

# -------------------------------
# Step 4: Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------------
# Step 5: Train Model
# -------------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -------------------------------
# Step 6: Predictions
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# Step 7: Accuracy Evaluation
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))