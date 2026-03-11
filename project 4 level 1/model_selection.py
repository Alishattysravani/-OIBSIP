import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 4 level 1\balanced_dataset.csv")

# Remove missing values
df = df.dropna(subset=['clean_text','category'])

# Input and output
X = df['clean_text'].astype(str)
y = df['category']

# Convert text into numerical features
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_features = vectorizer.fit_transform(X)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_features, y, test_size=0.2, random_state=42
)

# ---------------------------
# Naive Bayes Model
# ---------------------------
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

nb_pred = nb_model.predict(X_test)
nb_accuracy = accuracy_score(y_test, nb_pred)

# ---------------------------
# Logistic Regression Model
# ---------------------------
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_pred)

# ---------------------------
# Support Vector Machine
# ---------------------------
svm_model = LinearSVC()
svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)
svm_accuracy = accuracy_score(y_test, svm_pred)

# ---------------------------
# Print Results
# ---------------------------
print("Model Accuracy Comparison:\n")

print("Naive Bayes Accuracy:", nb_accuracy)
print("Logistic Regression Accuracy:", lr_accuracy)
print("SVM Accuracy:", svm_accuracy)

# Best model
best_accuracy = max(nb_accuracy, lr_accuracy, svm_accuracy)

print("\nBest Model Accuracy:", best_accuracy)