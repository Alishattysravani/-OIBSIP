import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.metrics import confusion_matrix

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
df = pd.read_csv(r"C:\Users\Sravani\OneDrive\Desktop\Data Analytics\project 4 level 1\balanced_dataset.csv")

# Remove missing values
df = df.dropna(subset=["clean_text", "category"])

# -----------------------------
# Step 2: Sentiment Distribution
# -----------------------------
plt.figure(figsize=(6,4))

df["category"].value_counts().plot(kind="bar")

plt.title("Sentiment Distribution in Twitter Data")
plt.xlabel("Sentiment Category")
plt.ylabel("Number of Tweets")

plt.show()

# -----------------------------
# Step 3: Word Cloud
# -----------------------------
text = " ".join(df["clean_text"].astype(str))

wordcloud = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(text)

plt.figure(figsize=(8,5))

plt.imshow(wordcloud)
plt.axis("off")
plt.title("Word Cloud of Tweets")

plt.show()

# -----------------------------
# Step 4: Confusion Matrix
# -----------------------------
# Example predicted values (replace with your model predictions)
y_true = df["category"].head(100)
y_pred = df["category"].sample(100, random_state=1)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,4))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.show()