# =========================
# Import Required Libraries
# =========================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS
)

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# =========================
# Load Dataset
# =========================

df = pd.read_csv("Womens Clothing E-Commerce Reviews.csv")

pd.set_option("display.max_columns", None)

print("=" * 70)
print("SENTIMENT ANALYSIS ON PRODUCT REVIEWS")
print("=" * 70)

# Rename blank first column
df.columns.values[0] = "Index"

# Dataset Information
print("\nFirst Five Records:\n")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

# =========================
# Exploratory Data Analysis
# =========================

print("\nRecommendation Distribution:")
print(df["Recommended IND"].value_counts())

plt.figure(figsize=(6,4))

df["Recommended IND"].value_counts().plot(kind="bar")

plt.title("Customer Recommendation Distribution")
plt.xlabel("Recommendation")
plt.ylabel("Number of Reviews")

plt.tight_layout()
plt.show()

# =========================
# Data Cleaning
# =========================

# Remove rows without review text
df = df.dropna(subset=["Review Text"])

# Fill missing title
df["Title"] = df["Title"].fillna("")

# Fill categorical columns
df["Division Name"] = df["Division Name"].fillna(df["Division Name"].mode()[0])

df["Department Name"] = df["Department Name"].fillna(df["Department Name"].mode()[0])

df["Class Name"] = df["Class Name"].fillna(df["Class Name"].mode()[0])

# Remove duplicate rows
df = df.drop_duplicates()

print("\nDataset Shape After Cleaning:")
print(df.shape)

# =========================
# Encode Categorical Columns
# =========================

label_encoder = LabelEncoder()

categorical_columns = ["Division Name","Department Name","Class Name"]

for column in categorical_columns:
    df[column] = label_encoder.fit_transform(df[column])

# =========================
# Combine Title + Review
# =========================

df["Text"] = df["Title"] + " " + df["Review Text"]

reviews = list(df["Text"])
target = df["Recommended IND"]

# =========================
# Tokenization
# =========================

tokenized_reviews = []

for review in reviews:
    tokenized_reviews.append(review.split())

# =========================
# Stopword Removal
# =========================

filtered_reviews = []

for review in tokenized_reviews:

    temp = []

    for word in review:

        if word.lower() not in ENGLISH_STOP_WORDS:
            temp.append(word)

    filtered_reviews.append(temp)

# =========================
# Join Tokens Again
# =========================

processed_reviews = []

for review in filtered_reviews:
    processed_reviews.append(" ".join(review))

processed_reviews = pd.Series(processed_reviews,name="Processed Reviews")

# =========================
# TF-IDF Vectorization
# =========================

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(processed_reviews)

y = target

print("\nVocabulary Size:", len(vectorizer.vocabulary_))

# =========================
# Train Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42)

print("\nTraining Samples :", len(y_train))
print("Testing Samples  :", len(y_test))

# =========================
# Train Naive Bayes Model
# =========================

naive_bayes_model = MultinomialNB()

naive_bayes_model.fit(X_train, y_train)

nb_predictions = naive_bayes_model.predict(X_test)

# =========================
# Train Linear SVM Model
# =========================

svm_model = LinearSVC()

svm_model.fit(X_train, y_train)

svm_predictions = svm_model.predict(X_test)

# =========================
# Naive Bayes Metrics
# =========================

nb_accuracy = accuracy_score(y_test, nb_predictions)
nb_precision = precision_score(y_test, nb_predictions)
nb_recall = recall_score(y_test, nb_predictions)
nb_f1 = f1_score(y_test, nb_predictions)

# =========================
# Linear SVM Metrics
# =========================

svm_accuracy = accuracy_score(y_test, svm_predictions)
svm_precision = precision_score(y_test, svm_predictions)
svm_recall = recall_score(y_test, svm_predictions)
svm_f1 = f1_score(y_test, svm_predictions)

# =========================
# Print Model Performance
# =========================

print("\n" + "=" * 70)
print("NAIVE BAYES RESULTS")
print("=" * 70)

print(f"Accuracy : {nb_accuracy:.4f}")
print(f"Precision: {nb_precision:.4f}")
print(f"Recall   : {nb_recall:.4f}")
print(f"F1 Score : {nb_f1:.4f}")

print("\nClassification Report:\n")
print(classification_report(y_test, nb_predictions))

print("\n" + "=" * 70)
print("LINEAR SVM RESULTS")
print("=" * 70)

print(f"Accuracy : {svm_accuracy:.4f}")
print(f"Precision: {svm_precision:.4f}")
print(f"Recall   : {svm_recall:.4f}")
print(f"F1 Score : {svm_f1:.4f}")

print("\nClassification Report:\n")
print(classification_report(y_test, svm_predictions))

# =========================
# Confusion Matrix - Naive Bayes
# =========================

cm_nb = confusion_matrix(y_test, nb_predictions)

disp = ConfusionMatrixDisplay(confusion_matrix=cm_nb,display_labels=["Not Recommended", "Recommended"])

disp.plot(cmap="Blues")

plt.title("Naive Bayes Confusion Matrix")

plt.tight_layout()

plt.show()

# =========================
# Confusion Matrix - Linear SVM
# =========================

cm_svm = confusion_matrix(y_test, svm_predictions)

disp = ConfusionMatrixDisplay(confusion_matrix=cm_svm,display_labels=["Not Recommended", "Recommended"])

disp.plot(cmap="Greens")

plt.title("Linear SVM Confusion Matrix")

plt.tight_layout()

plt.show()

# =========================
# Model Comparison Visualization
# =========================

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

naive_bayes_scores = [nb_accuracy,nb_precision,nb_recall,nb_f1]

svm_scores = [svm_accuracy,svm_precision,svm_recall,svm_f1]

x = range(len(metrics))

plt.figure(figsize=(8,5))

plt.bar([i - 0.2 for i in x],naive_bayes_scores,width=0.4,label="Naive Bayes")

plt.bar([i + 0.2 for i in x],svm_scores,width=0.4,label="Linear SVM")

plt.xticks(x, metrics)

plt.ylim(0, 1.05)

plt.ylabel("Score")

plt.title("Model Performance Comparison")

plt.legend()

plt.tight_layout()

plt.show()

# =========================
# Sentiment Distribution
# =========================

plt.figure(figsize=(6,4))

df["Recommended IND"].value_counts().plot(kind="bar",color=["tomato", "steelblue"])

plt.title("Sentiment Distribution After Cleaning")

plt.xlabel("Recommendation")

plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.show()

# =========================
# Dataset Summary
# =========================

print("\n" + "=" * 70)
print("DATASET SUMMARY")
print("=" * 70)

print(f"Total Reviews        : {len(df)}")
print(f"Training Samples     : {len(y_train)}")
print(f"Testing Samples      : {len(y_test)}")
print(f"Vocabulary Size      : {len(vectorizer.vocabulary_)}")
